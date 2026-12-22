from __future__ import annotations

import json
import os
import sys
from argparse import (ArgumentParser, BooleanOptionalAction, _StoreFalseAction,
                      _StoreTrueAction)
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

PRIMARY_SAMPLE_KEYS = (
    "id",
    "question",
    "questions",
    "answer",
    "tier",
    "source_type",
    "domain",
)

# ``</think>`` is used by the existing reasoning models. K2-Horizon uses one
# of the IFM terminators instead, depending on the reasoning mode selected by
# its chat template. Keep the complete set here so all generation paths use
# the same extraction behavior.
K2_REASONING_TERMINATORS = (
    "</ifm|think>",
    "</ifm|think_fast>",
    "</ifm|think_faster>",
)
REASONING_TERMINATORS = ("</think>", *K2_REASONING_TERMINATORS)


def flatten_olmo3_rope_parameters(config: Any) -> Any:
    """Normalize OLMo-3 RoPE config after HF parsing for vLLM's OLMo adapter."""
    if getattr(config, "model_type", None) != "olmo3":
        return config

    rope_parameters = getattr(config, "rope_parameters", None)
    if not isinstance(rope_parameters, dict):
        return config

    full_attention = rope_parameters.get("full_attention")
    if not isinstance(full_attention, dict):
        return config

    flattened = dict(full_attention)
    rope_theta = rope_parameters.get("rope_theta", getattr(config, "rope_theta", None))
    if rope_theta is not None:
        flattened.setdefault("rope_theta", rope_theta)

    if flattened.get("rope_theta") is not None:
        config.rope_theta = flattened["rope_theta"]

    config.rope_parameters = flattened
    config.rope_scaling = {
        key: value for key, value in flattened.items() if key != "rope_theta"
    }
    return config


# K2-Horizon's remote-code config ships a TP plan but no PP plan, which vLLM's
# Transformers backend needs to split the model into pipeline stages. The
# model uses the standard decoder layout, and each decoder layer returns a
# plain hidden-state tensor, matching vLLM's pass-through stub for skipped
# modules. vLLM only reads the plan's keys and their order.
K2_HORIZON_PP_PLAN = {
    "embed_tokens": (["input_ids"], ["inputs_embeds"]),
    "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
    "norm": (["hidden_states"], ["hidden_states"]),
}


def add_k2_horizon_pp_plan(config: Any) -> Any:
    """Attach a pipeline-parallel plan to K2-Horizon configs that lack one."""
    if getattr(config, "model_type", None) != "k2_horizon":
        return config
    if not getattr(config, "base_model_pp_plan", None):
        config.base_model_pp_plan = {
            name: (list(inputs), list(outputs))
            for name, (inputs, outputs) in K2_HORIZON_PP_PLAN.items()
        }
    return config


def normalize_hf_config(config: Any) -> Any:
    """Apply all model-specific config fixes needed before vLLM loads a model."""
    return add_k2_horizon_pp_plan(flatten_olmo3_rope_parameters(config))


def child_args(args, stage, filename, parser: ArgumentParser):
    # Start with the distributed launcher wrapper shared by all child stages.
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(args.dp_size),
        os.path.abspath(filename),
        "--stage",
        stage,
    ]

    # Mirror the calling script's parser so each script controls its own child CLI.
    for action in parser._actions:
        # Skip positional args, argparse's synthetic help flag, and stage because
        # the parent sets stage explicitly for each child process.
        if not action.option_strings or action.dest in ("help", "stage"):
            continue
        # Some runtime-only attributes, such as rank and dp_size, are not parser
        # options and should not be forwarded as command-line arguments.
        if not hasattr(args, action.dest):
            continue

        value = getattr(args, action.dest)
        # A None value means the option was omitted and has no useful CLI value
        # to reconstruct for the child.
        if value is None:
            continue

        # Prefer the long option name so reconstructed commands are readable and
        # stable even when a short alias exists.
        option = next(
            (
                option_string
                for option_string in action.option_strings
                if option_string.startswith("--")
            ),
            action.option_strings[0],
        )
        # store_true/store_false flags are presence-based; only emit the flag
        # when doing so reproduces the parsed boolean value.
        if isinstance(action, _StoreTrueAction):
            if value:
                cmd.append(option)
            continue
        if isinstance(action, _StoreFalseAction):
            if not value:
                cmd.append(option)
            continue
        # BooleanOptionalAction already has --foo/--no-foo forms, so emit the
        # form that matches the parsed value.
        if isinstance(action, BooleanOptionalAction):
            cmd.append(option if value else f"--no-{option.removeprefix('--')}")
            continue
        # Multi-value args are reconstructed by repeating the option for each
        # parsed item, which argparse accepts for append-style actions.
        if isinstance(value, (list, tuple)):
            for item in value:
                cmd.extend([option, str(item)])
            continue

        # All remaining parser actions are simple option-value pairs.
        cmd.extend([option, str(value)])
    return cmd


# Plain-text stop strings added for answer generation. They guard against
# few-shot and chat-template bleed in the answer, but they also occur in
# ordinary reasoning (e.g. "**Formulate the Answer:**"), where they truncate
# thinking before its close marker. ``generate_bounded_rollouts`` can defer
# them until after reasoning.
ANSWER_TEXT_STOPS = ("Question:", "Answer:", "assistant", "_end", "_start")


def load_model(
    model_name: str,
    max_model_len: int,
    is_judge: bool = False,
    trust_remote_code: bool = True,
    enable_expert_parallel: bool = False,
    **llm_kwargs: Any,
) -> tuple[LLM, Any, SamplingParams, LoRARequest | None]:
    """Load a vLLM model, matching tokenizer, and default sampling configuration.

    Base-answer generation uses extra stop strings so few-shot prompt markers and
    chat sentinels do not bleed into completions. Judge models skip those stops
    because their output format is controlled by the judge prompt and caller-set
    sampling parameters.
    """
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    is_lora = "lora" in model_name
    lora_request = None
    if is_lora:
        lora_request = LoRARequest("lora_modules", 1, model_name)
        # /path/to/model_name/checkpoint-X
        model_name = model_name.split("/")[-2].replace("__", "/")
    llm_kwargs.setdefault("hf_overrides", normalize_hf_config)
    model = LLM(
        model_name,
        max_model_len=max_model_len,
        enable_lora=is_lora,
        trust_remote_code=trust_remote_code,
        enable_expert_parallel=enable_expert_parallel,
        **llm_kwargs,
    )
    tokenizer_source = llm_kwargs.get("tokenizer", model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source, trust_remote_code=trust_remote_code
    )
    sampling_params = model.get_default_sampling_params()
    if not is_judge:
        sampling_params.stop = [
            *(sampling_params.stop or []),
            *ANSWER_TEXT_STOPS[:2],
            "</s>",
            "<|im_end|>",
            "<|endoftext|>",
            *ANSWER_TEXT_STOPS[2:],
        ]
    return model, tokenizer, sampling_params, lora_request


def local_model_type(model_name: str) -> str | None:
    """Read model_type from a local Hugging Face config when available."""
    config_path = os.path.join(model_name, "config.json")
    try:
        with open(config_path, encoding="utf-8") as fp:
            config = json.load(fp)
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    model_type = config.get("model_type") if isinstance(config, dict) else None
    return model_type if isinstance(model_type, str) else None


def get_model_type(
    model: Any, model_name: str | None = None
) -> str | None:
    """Return the loaded model type, falling back to a local config.

    vLLM exposes the Hugging Face config through slightly different engine
    attributes across releases. A local checkpoint remains a reliable fallback
    when that metadata is unavailable on the loaded engine.
    """
    engine = getattr(model, "llm_engine", None)
    model_config = getattr(engine, "model_config", None)
    if model_config is None:
        vllm_config = getattr(engine, "vllm_config", None)
        model_config = getattr(vllm_config, "model_config", None)
    config = getattr(model_config, "hf_config", None)
    if isinstance(config, dict):
        loaded_model_type = config.get("model_type")
    else:
        loaded_model_type = getattr(config, "model_type", None)
    if isinstance(loaded_model_type, str):
        return loaded_model_type
    return local_model_type(model_name) if model_name is not None else None


def get_sample_questions(sample: dict[str, Any]) -> list[str]:
    """Normalize single-question and multi-question sample schemas.

    Some records contain one canonical ``question`` while others contain multiple
    rephrasings under ``questions``. Returning a list gives prompt expansion and
    result reconstruction one consistent representation.
    """
    if "question" in sample:
        return [sample["question"]]
    if "questions" in sample:
        return sample["questions"]
    raise KeyError(
        "Expected sample to contain either 'question' or 'questions'"
    )


def build_prompt_indices(
    dataset: list[dict[str, Any]], num_rollouts: int
) -> list[tuple[int, int, int]]:
    """Return flat prompt coordinates for sample, question, and rollout.

    Generation runs over a one-dimensional prompt list, butscoring needs to put
    each completion back under the original dataset sample. These triples provide
    that reversible mapping.
    """
    prompt_indices = []
    for sample_index, sample in enumerate(dataset):
        for question_index, _ in enumerate(get_sample_questions(sample)):
            for rollout_index in range(num_rollouts):
                prompt_indices.append(
                    (sample_index, question_index, rollout_index)
                )
    return prompt_indices


def strip_think(
    response: str, terminators: tuple[str, ...] = REASONING_TERMINATORS
) -> str:
    """Drop hidden reasoning prefixes emitted before the first close marker.

    Reasoning models may include deliberation before their final answer. The
    evaluation path only wants the answer-facing suffix, so text through the
    first applicable close marker is removed when present. ``terminators`` is
    optional for callers that know the exact reasoning mode; the default keeps
    legacy and K2-Horizon completions compatible.
    """
    matches = [
        (index, marker)
        for marker in terminators
        if (index := response.find(marker)) != -1
    ]
    if matches:
        index, marker = min(matches, key=lambda match: match[0])
        index += len(marker)
        response = response[index:].strip("\n")

    return response


def process_input(
    model: LLM,
    model_input: list[str],
    sampling_params: SamplingParams | list[SamplingParams],
    lora_request: LoRARequest | None = None,
    use_tqdm: bool = False,
) -> tuple[list[list[str]], int]:
    """Generate completions and summarize finish failures.

    vLLM returns a list of prompt outputs, each with one or more candidate texts.
    This helper preserves that nesting, strips reasoning prefixes, and counts
    completions that stopped due to length or abort conditions.
    """
    generate_kwargs: dict[str, Any] = {"sampling_params": sampling_params}
    if lora_request is not None:
        generate_kwargs["lora_request"] = lora_request
    outputs = model.generate(model_input, use_tqdm=use_tqdm, **generate_kwargs)

    answers = [
        [strip_think(o.text).strip() for o in out.outputs] for out in outputs
    ]

    finish = [o.finish_reason for out in outputs for o in out.outputs]
    didnt_finish = sum(1 for reason in finish if reason in ("length", "abort"))
    return answers, didnt_finish
