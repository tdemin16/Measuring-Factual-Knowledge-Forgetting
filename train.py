"""Minimal TRL SFT entrypoint.

Example:
    torchrun --nproc-per-node 8 train.py \
      --model_name_or_path allenai/Olmo-3-1025-7B \
      --tokenizer_name_or_path allenai/Olmo-3-1025-7B-Instruct \
      --train_files data/dolci_think_subset_no_think.parquet \
      --fsdp_transformer_layer_cls_to_wrap Olmo3DecoderLayer
"""

import argparse
import math
import os

import torch
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer


class ChatTemplateAssistantCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.add_think_prefill = (
            "olmo-3-7b-think" in str(tokenizer.name_or_path).lower()
        )

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        input_ids = []
        labels = []

        for example in examples:
            messages = self._add_think_prefill(example["messages"])
            token_ids = self._apply_chat_template(messages)
            label_ids = [-100] * len(token_ids)

            for index, message in enumerate(messages):
                if message["role"] != "assistant":
                    continue
                start = len(
                    self._apply_chat_template(
                        messages[:index],
                        add_generation_prompt=True,
                    )
                )
                end = len(self._apply_chat_template(messages[: index + 1]))
                label_ids[start:end] = token_ids[start:end]

            input_ids.append(token_ids[: self.max_length])
            labels.append(label_ids[: self.max_length])

        return self._pad(input_ids, labels)

    def _add_think_prefill(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        if not self.add_think_prefill:
            return messages

        prepared_messages = []
        for message in messages:
            if message["role"] != "assistant" or message["content"].startswith(
                "<think>"
            ):
                prepared_messages.append(message)
                continue
            prepared_messages.append(
                {**message, "content": "<think>" + message["content"]}
            )
        return prepared_messages

    def _apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = False,
    ) -> list[int]:
        encoding = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
        )
        return encoding["input_ids"]

    def _pad(
        self, input_ids: list[list[int]], labels: list[list[int]]
    ) -> dict[str, torch.Tensor]:
        max_length = max(len(ids) for ids in input_ids)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for ids, label_ids in zip(input_ids, labels):
            pad_length = max_length - len(ids)
            batch_input_ids.append(
                ids + [self.tokenizer.pad_token_id] * pad_length
            )
            batch_attention_mask.append([1] * len(ids) + [0] * pad_length)
            batch_labels.append(label_ids + [-100] * pad_length)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                batch_attention_mask, dtype=torch.long
            ),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


class FkrSFTTrainer(SFTTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        sync_model_eos_token(self._tokenizer, self.model)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        if self.args.use_liger_kernel:
            inputs["skip_logits"] = True
        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


class WandbArgConfigCallback(TrainerCallback):
    def __init__(self, script_args: argparse.Namespace):
        self.script_args = vars(script_args)

    def on_train_begin(self, args, state, control, **kwargs):
        try:
            import wandb
        except ImportError:
            return

        if wandb.run is not None:
            wandb.config.update(self.script_args, allow_val_change=True)


def evenly_spaced_checkpoint_steps(
    total_steps: int, num_checkpoints: int
) -> list[int]:
    """Return unique optimizer steps spaced across the full training run."""
    if total_steps < 1:
        return []
    if num_checkpoints < 1:
        raise ValueError("num_checkpoints must be positive")
    return sorted(
        {
            math.ceil(checkpoint * total_steps / num_checkpoints)
            for checkpoint in range(1, num_checkpoints + 1)
        }
    )


class EvenlySpacedCheckpointCallback(TrainerCallback):
    """Save checkpoints at evenly spaced optimizer-step targets."""

    def __init__(self, num_checkpoints: int):
        self.num_checkpoints = num_checkpoints
        self.checkpoint_steps: set[int] = set()

    def on_train_begin(self, args, state, control, **kwargs):
        self.checkpoint_steps = set(
            evenly_spaced_checkpoint_steps(state.max_steps, self.num_checkpoints)
        )
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                "Checkpoint schedule: "
                f"total_steps={state.max_steps}, "
                f"target_steps={sorted(self.checkpoint_steps)}"
            )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.checkpoint_steps:
            control.should_save = True
            control.should_evaluate = True
        return control


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal torchrun + TRL SFT script for parquet training files."
    )
    parser.add_argument(
        "--model_name_or_path",
        default="allenai/Olmo-3-1025-7B",
        help="Base model to fine-tune.",
    )
    parser.add_argument(
        "--tokenizer_name_or_path",
        default="allenai/Olmo-3-7B-Instruct",
        help="Tokenizer source. Defaults to --model_name_or_path.",
    )
    parser.add_argument(
        "--eos_token",
        default="auto",
        help=(
            "EOS/end-of-turn token passed to TRL. Use 'auto' to prefer <|im_end|> "
            "when present, or 'none' to keep the tokenizer default."
        ),
    )
    parser.add_argument("--exp_name", default="debug/")
    parser.add_argument("--checkpoint_dir", default="checkpoints/debug/")
    parser.add_argument(
        "--train_files",
        nargs="+",
        default=["data/dolci_think_subset.parquet"],
        help="One or more training parquet files.",
    )
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument(
        "--attn_implementation",
        default="sdpa",
        help='Attention implementation for from_pretrained, e.g. "flash_attention_2", "sdpa", or "none".',
    )
    parser.add_argument("--num_train_epochs", type=float, default=1)
    parser.add_argument(
        "--steps",
        type=int,
        default=-1,
        help="Maximum optimizer steps to train for. Set to 0 or negative to train by epochs.",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.1)
    parser.add_argument("--lr_scheduler", default="cosine")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--clip_grad", type=float, default=1.0)
    parser.add_argument("--micro_batch_size", type=int, default=32)
    parser.add_argument(
        "--total_batch_size",
        type=int,
        default=128,
        help="Global effective train batch size.",
    )
    parser.add_argument("--per_device_eval_batch_size", type=int, default=32)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument(
        "--num_checkpoints",
        type=int,
        default=10,
        help="Number of checkpoints to save evenly across training steps.",
    )
    parser.add_argument(
        "--fsdp",
        default="full_shard auto_wrap",
        help='FSDP mode passed to transformers, e.g. "full_shard auto_wrap".',
    )
    parser.add_argument(
        "--fsdp_transformer_layer_cls_to_wrap",
        default=None,
        help="Optional decoder layer class name, e.g. Olmo3DecoderLayer.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gradient_checkpointing", action="store_true", default=True
    )
    parser.add_argument(
        "--no_gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
    )
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no_bf16", dest="bf16", action="store_false")
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument(
        "--use_liger_kernel", action="store_true", default=False
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        default=False,
        help="Enable LoRA fine-tuning with a fixed rank of 16.",
    )
    parser.add_argument("--report_to", nargs="*", default=["none"])
    args = parser.parse_args()
    if args.num_checkpoints < 1:
        parser.error("--num_checkpoints must be positive")
    return args


def check_files(paths: list[str], kind: str) -> list[str]:
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"Missing {kind} file(s): {missing}")
    return paths


def load_parquet_dataset(paths: list[str]):
    pieces = [
        load_dataset("parquet", data_files=path, split="train")
        for path in paths
    ]
    if len(pieces) == 1:
        return pieces[0]
    return concatenate_datasets(pieces)


def normalize_messages(messages) -> list[dict[str, str]]:
    return [
        {"role": str(message["role"]), "content": str(message["content"])}
        for message in messages
    ]


def prepare_dataset(dataset):
    dataset = dataset.select_columns(["messages"])
    return dataset.map(
        lambda example: {"messages": normalize_messages(example["messages"])},
    )


def resolve_eos_token(tokenizer, requested_eos_token: str | None) -> str | None:
    if requested_eos_token is None or requested_eos_token.lower() in {
        "none",
        "null",
        "",
    }:
        return None
    if requested_eos_token.lower() != "auto":
        return requested_eos_token
    if "<|im_end|>" in tokenizer.get_vocab():
        return "<|im_end|>"
    return None


def sync_model_eos_token(tokenizer, model) -> None:
    if tokenizer.eos_token_id is None:
        return
    model.config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id


def infer_fsdp_transformer_layer_cls(model) -> str | None:
    model_type = getattr(model.config, "model_type", None)
    return {
        "qwen3": "Qwen3DecoderLayer",
        "olmo3": "Olmo3DecoderLayer",
    }.get(model_type)


def validate_tokenizer_model_compatibility(tokenizer, model) -> None:
    num_embeddings = model.get_input_embeddings().num_embeddings
    if len(tokenizer) > num_embeddings:
        raise ValueError(
            f"Tokenizer has {len(tokenizer)} tokens, but model input embeddings "
            f"have only {num_embeddings} rows. Use a compatible tokenizer or resize "
            "the model embeddings before training."
        )
    if tokenizer.pad_token_id is None:
        raise ValueError(
            "Tokenizer must have a pad token for batched training."
        )


def infer_gradient_accumulation_steps(
    args: argparse.Namespace,
) -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_batch_size = args.micro_batch_size * world_size
    assert args.total_batch_size >= local_batch_size
    assert args.total_batch_size % local_batch_size == 0
    return args.total_batch_size // local_batch_size, world_size


def resolve_fsdp(args: argparse.Namespace) -> tuple[str, str]:
    fsdp = args.fsdp.strip() if args.fsdp is not None else ""
    if args.lora:
        return "", "disabled because LoRA is enabled"
    if fsdp.lower() in {"", "none", "null", "false", "0"}:
        return "", "disabled"
    return fsdp, fsdp


def build_lora_config(args: argparse.Namespace):
    if not args.lora:
        return None
    try:
        from peft import LoraConfig, TaskType
    except ImportError as exc:
        raise ImportError(
            "LoRA training requires the `peft` package to be installed."
        ) from exc

    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules="all-linear",
    )


def main() -> None:
    args = parse_args()
    max_steps = args.steps if args.steps > 0 else -1
    train_files = check_files(args.train_files, "training")
    gradient_accumulation_steps, world_size = infer_gradient_accumulation_steps(
        args
    )
    peft_config = build_lora_config(args)
    fsdp, fsdp_description = resolve_fsdp(args)

    if int(os.environ.get("RANK", "0")) == 0:
        print("Training files:")
        for path in train_files:
            print(f"  {path}")
        print(f"LoRA: {'enabled, rank=16' if args.lora else 'disabled'}")
        print(f"FSDP: {fsdp_description}")
        print("Validation set: 200 samples split from training dataset")
        print(
            "Batching: "
            f"micro_batch_size={args.micro_batch_size}, "
            f"world_size={world_size}, "
            f"gradient_accumulation_steps={gradient_accumulation_steps}, "
            f"total_batch_size={args.total_batch_size}"
        )
        if max_steps > 0:
            print(f"Training length: max_steps={max_steps}")
        else:
            print(f"Training length: num_train_epochs={args.num_train_epochs}")

    tokenizer_name_or_path = (
        args.tokenizer_name_or_path or args.model_name_or_path
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name_or_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_token = resolve_eos_token(tokenizer, args.eos_token)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Tokenizer: {tokenizer_name_or_path}")
        if eos_token is not None:
            print(f"EOS token: {eos_token}")

    train_dataset = load_parquet_dataset(train_files)
    train_dataset = prepare_dataset(train_dataset)
    split_dataset = train_dataset.train_test_split(
        test_size=200, seed=args.seed
    )
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    model_dtype = (
        torch.bfloat16
        if args.bf16
        else torch.float16 if args.fp16 else torch.float32
    )
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": model_dtype,
        "device_map": None,
    }
    if args.attn_implementation.lower() != "none":
        model_kwargs["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        **model_kwargs,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    validate_tokenizer_model_compatibility(tokenizer, model)

    fsdp_transformer_layer_cls_to_wrap = args.fsdp_transformer_layer_cls_to_wrap
    if "auto_wrap" in fsdp and fsdp_transformer_layer_cls_to_wrap is None:
        fsdp_transformer_layer_cls_to_wrap = infer_fsdp_transformer_layer_cls(
            model
        )
        if fsdp_transformer_layer_cls_to_wrap is None:
            raise ValueError(
                "FSDP auto_wrap is enabled, but no transformer layer class could "
                "be inferred. Pass --fsdp_transformer_layer_cls_to_wrap explicitly."
            )

    fsdp_config = {
        "activation_checkpointing": args.gradient_checkpointing,
        "backward_prefetch": "backward_pre",
        "forward_prefetch": False,
        "use_orig_params": True,
    }
    if fsdp and fsdp_transformer_layer_cls_to_wrap is not None:
        fsdp_config["transformer_layer_cls_to_wrap"] = (
            fsdp_transformer_layer_cls_to_wrap
        )

    training_args = SFTConfig(
        output_dir=args.checkpoint_dir,
        do_train=True,
        do_eval=True,
        prediction_loss_only=True,
        eval_strategy="no",
        save_strategy="no",
        eval_on_start=True,
        save_total_limit=args.num_checkpoints,
        logging_steps=args.logging_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.lr_warmup_ratio,
        lr_scheduler_type=args.lr_scheduler,
        weight_decay=args.weight_decay,
        max_grad_norm=args.clip_grad,
        num_train_epochs=args.num_train_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=args.micro_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_length=args.max_length,
        bf16=args.bf16,
        fp16=args.fp16,
        tf32=torch.cuda.is_available(),
        gradient_checkpointing=False,
        fsdp=fsdp,
        fsdp_config=fsdp_config if fsdp else None,
        optim="adamw_torch_fused",
        report_to=args.report_to,
        run_name=args.exp_name,
        seed=args.seed,
        eos_token=eos_token,
        remove_unused_columns=False,
        completion_only_loss=False,
        assistant_only_loss=False,
        packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        use_liger_kernel=args.use_liger_kernel,
    )

    trainer = FkrSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=ChatTemplateAssistantCollator(tokenizer, args.max_length),
        peft_config=peft_config,
        callbacks=[
            WandbArgConfigCallback(args),
            EvenlySpacedCheckpointCallback(args.num_checkpoints),
        ],
    )
    trainer.train()


if __name__ == "__main__":
    main()
