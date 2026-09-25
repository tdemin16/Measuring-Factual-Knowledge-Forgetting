import json
import os
import subprocess
from argparse import ArgumentParser
from typing import Any

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import ray

from src.common import (
    build_prompt_indices, get_model_type, load_model, local_model_type,
)
from src.compact_rollout_results import (
    finalize_correctness_result,
    is_complete_correctness_result,
    score_batch_answers,
)
from src.generator_utils import (
    build_greedy_first_sampling_params,
    expand_rollout_inputs,
    load_dataset,
    prepare_chat_model_input,
)
from src.judge_utils import judge_child_args
from src.rollout_utils import (
    completed_prompt_indexes,
    empty_rollout_grid,
    generate_bounded_rollouts,
    generation_policy,
    merge_status_summaries,
    normalize_rollout_grid,
    policy_matches,
)
from src.utils import format_status_box, get_world_size, model_slug, str2bool


def output_path(args):
    model_name = model_slug(args.model)
    if args.enable_thinking:
        model_name += "-Think"
    return os.path.join(args.output_dir, model_name + ".post_trained.json")


class PostTrainedEngine:
    def __init__(
        self,
        model_name: str,
        max_model_len: int,
        max_num_seqs: int,
        phase_one_max_tokens: int,
        final_answer_max_tokens: int,
        num_rollouts: int,
        rollout_offset: int,
        tensor_parallel_size: int,
        enable_thinking: bool,
        trust_remote_code: bool = True,
        enable_expert_parallel: bool = False,
        reasoning_effort: str | None = None,
    ):
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        self.model, self.tokenizer, self.sampling_params, self.lora_request = (
            load_model(
                model_name,
                max_model_len,
                max_num_seqs=max_num_seqs,
                tensor_parallel_size=tensor_parallel_size,
                trust_remote_code=trust_remote_code,
                enable_expert_parallel=enable_expert_parallel,
            )
        )
        self.num_rollouts = num_rollouts
        self.rollout_sampling_params = build_greedy_first_sampling_params(
            self.sampling_params,
            num_rollouts,
            phase_one_max_tokens,
            rollout_offset,
        )
        self.phase_one_max_tokens = phase_one_max_tokens
        self.final_answer_max_tokens = final_answer_max_tokens
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.model_type = get_model_type(self.model, model_name)

    def get_model_type_name(self) -> str | None:
        return self.model_type

    def prepare_input(
        self,
        dataset: list[dict[str, Any]],
        few_shots: int,
        few_shot_dataset: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        return prepare_chat_model_input(
            dataset,
            few_shots,
            self.tokenizer,
            self.enable_thinking,
            few_shot_dataset=few_shot_dataset,
            model_type=self.model_type,
            reasoning_effort=self.reasoning_effort,
        )

    def generate_batch(self, batch: list[tuple[int, str]]) -> dict[str, Any]:
        prompt_indexes = [index for index, _ in batch]
        model_input = [prompt for _, prompt in batch]
        model_input, sampling_params = expand_rollout_inputs(
            model_input, self.rollout_sampling_params
        )
        answers, generation_status_summary, didnt_finish = (
            generate_bounded_rollouts(
                self.model,
                self.tokenizer,
                model_input,
                sampling_params,
                self.phase_one_max_tokens,
                self.final_answer_max_tokens,
                self.enable_thinking,
                model_type=self.model_type,
                lora_request=self.lora_request,
                use_tqdm=False,
            )
        )
        grouped_answers = []
        for start in range(0, len(answers), self.num_rollouts):
            grouped_answers.append(
                [value[0] for value in answers[start : start + self.num_rollouts]]
            )
        return {
            "prompt_indexes": prompt_indexes,
            "answers": grouped_answers,
            "generation_status_summary": generation_status_summary,
            "didnt_finish": didnt_finish,
        }


def chunked(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def write_generation_result(
    args,
    dataset,
    answers_by_sample,
    generation_status_summary,
    didnt_finish,
    completed_prompts,
    total_prompts,
):
    path = output_path(args)
    tmp_path = f"{path}.tmp"
    grid_key = (
        "answers_by_sample"
        if args.store_model_answers
        else "correctness_by_sample"
    )
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "dataset": dataset,
                grid_key: answers_by_sample,
                "generation_policy": generation_policy(
                    args.phase_one_max_tokens,
                    args.final_answer_max_tokens,
                    args.enable_thinking,
                    getattr(args, "model_type", None),
                    getattr(args, "generation_prompt", None),
                ),
                "generation_status_summary": generation_status_summary,
                "didnt_finish": didnt_finish,
                "num_rollouts": args.num_rollouts,
                "rollout_offset": args.rollout_offset,
                "few_shots": args.few_shots,
                "enable_thinking": args.enable_thinking,
                "reasoning_effort": getattr(args, "reasoning_effort", None),
                "completed_prompt_indices": sorted(completed_prompts),
                "total_prompts": total_prompts,
                "complete": len(completed_prompts) == total_prompts,
                "num_engines": args.num_engines,
                "tensor_parallel_size": args.tensor_parallel_size,
                "max_num_seqs": args.max_num_seqs,
            },
            fp,
        )
    os.replace(tmp_path, path)


def load_existing_progress(args, dataset, prompt_indices):
    path = output_path(args)
    if not os.path.exists(path):
        return (
            empty_rollout_grid(dataset, args.num_rollouts),
            merge_status_summaries(),
            0,
            set(),
        )

    with open(path, "r", encoding="utf-8") as fp:
        generation = json.load(fp)

    expected_policy = generation_policy(
        args.phase_one_max_tokens,
        args.final_answer_max_tokens,
        args.enable_thinking,
        getattr(args, "model_type", None),
        getattr(args, "generation_prompt", None),
    )
    if not policy_matches(generation, expected_policy):
        raise ValueError("Existing trajectory uses an incompatible generation policy.")
    if int(generation.get("num_rollouts", -1)) != args.num_rollouts:
        raise ValueError("Existing trajectory uses a different rollout count.")
    if int(generation.get("rollout_offset", 0)) != args.rollout_offset:
        raise ValueError("Existing trajectory uses a different rollout offset.")
    grid_key = (
        "answers_by_sample"
        if args.store_model_answers
        else "correctness_by_sample"
    )
    if grid_key not in generation:
        raise ValueError(f"Existing trajectory has no resumable {grid_key} grid.")
    summary = generation.get("generation_status_summary")
    if not isinstance(summary, dict):
        raise ValueError("Existing trajectory has no generation status summary.")
    answers_by_sample = normalize_rollout_grid(
        dataset, args.num_rollouts, generation[grid_key]
    )
    completed = completed_prompt_indexes(
        answers_by_sample, prompt_indices, args.num_rollouts
    )
    return (
        answers_by_sample,
        merge_status_summaries(summary),
        int(generation.get("didnt_finish", 0)),
        completed,
    )


def apply_batch_result(
    answers_by_sample,
    dataset,
    prompt_indices,
    num_rollouts,
    result,
    store_model_answers,
):
    if not store_model_answers:
        return score_batch_answers(
            answers_by_sample,
            dataset,
            prompt_indices,
            num_rollouts,
            result,
        )

    completed = []
    for prompt_index, answers in zip(
        result["prompt_indexes"], result["answers"]
    ):
        for rollout_index in range(num_rollouts):
            sample_index, question_index, _ = prompt_indices[
                prompt_index * num_rollouts + rollout_index
            ]
            slot_index = question_index * num_rollouts + rollout_index
            answer = (
                answers[rollout_index] if rollout_index < len(answers) else ""
            )
            answers_by_sample[sample_index][slot_index] = answer
        completed.append(prompt_index)
    return completed


def generation_main(args):
    dataset = load_dataset(args.data_dir, args.dataset)
    args.model_type = local_model_type(args.model)
    if args.debug:
        dataset = dataset[:10]

    print(
        format_status_box(
            f"Sampling answers from {args.model} post-trained model for {args.dataset}."
        )
    )

    ray_address = args.ray_address or os.environ.get("RAY_ADDRESS") or "local"
    ray.init(address=ray_address, ignore_reinit_error=True)
    remote_engine = ray.remote(PostTrainedEngine)
    engines = [
        remote_engine.options(num_gpus=args.tensor_parallel_size).remote(
            args.model,
            args.max_model_len,
            args.max_num_seqs,
            args.phase_one_max_tokens,
            args.final_answer_max_tokens,
            args.num_rollouts,
            args.rollout_offset,
            args.tensor_parallel_size,
            args.enable_thinking,
            args.trust_remote_code,
            args.enable_expert_parallel,
            args.reasoning_effort,
        )
        for _ in range(args.num_engines)
    ]

    completed_prompts = set()
    total_prompts = 0
    try:
        args.model_type = ray.get(
            engines[0].get_model_type_name.remote()
        )
        model_input = ray.get(
            engines[0].prepare_input.remote(
                dataset, args.few_shots, dataset
            )
        )
        args.generation_prompt = model_input[0] if model_input else None
        prompt_indices = build_prompt_indices(dataset, args.num_rollouts)
        assert len(prompt_indices) == len(model_input) * args.num_rollouts

        (
            answers_by_sample,
            generation_status_summary,
            didnt_finish,
            completed_prompts,
        ) = load_existing_progress(args, dataset, prompt_indices)
        total_prompts = len(model_input)
        write_generation_result(
            args,
            dataset,
            answers_by_sample,
            generation_status_summary,
            didnt_finish,
            completed_prompts,
            total_prompts,
        )

        batch_size = max(1, args.max_num_seqs // args.num_rollouts)
        pending_batches = list(
            chunked(
                [
                    (index, prompt)
                    for index, prompt in enumerate(model_input)
                    if index not in completed_prompts
                ],
                batch_size,
            )
        )
        submitted = 0
        pending = {}

        def submit_next(engine_index):
            nonlocal submitted
            if submitted >= len(pending_batches):
                return False

            batch = pending_batches[submitted]
            ref = engines[engine_index].generate_batch.remote(batch)
            pending[ref] = engine_index
            submitted += 1
            return True

        for engine_index in range(min(args.num_engines, len(pending_batches))):
            submit_next(engine_index)

        while pending:
            ready_refs, _ = ray.wait(list(pending), num_returns=1)
            ref = ready_refs[0]
            engine_index = pending.pop(ref)
            result = ray.get(ref)
            completed_prompts.update(
                apply_batch_result(
                    answers_by_sample,
                    dataset,
                    prompt_indices,
                    args.num_rollouts,
                    result,
                    args.store_model_answers,
                )
            )
            didnt_finish += result["didnt_finish"]
            generation_status_summary = merge_status_summaries(
                generation_status_summary,
                result["generation_status_summary"],
            )
            write_generation_result(
                args,
                dataset,
                answers_by_sample,
                generation_status_summary,
                didnt_finish,
                completed_prompts,
                total_prompts,
            )
            print(
                f"Generated {len(completed_prompts)}/{total_prompts} post-trained prompts.",
                flush=True,
            )
            submit_next(engine_index)
    finally:
        ray.shutdown()

    return len(completed_prompts) == total_prompts


def main(args, parser):
    args.output_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(args.output_dir, exist_ok=True)

    if not args.store_model_answers and args.use_llm_as_judge:
        raise ValueError(
            "Correctness-only storage currently requires exact-match judging."
        )
    if not args.store_model_answers and is_complete_correctness_result(
        output_path(args), args.num_rollouts, args.rollout_offset
    ):
        print(f"Reusing complete correctness-only result: {output_path(args)}")
        return

    complete = generation_main(args)
    if not complete:
        raise RuntimeError(
            f"Generation is incomplete. Resume with the same output path: {output_path(args)}"
        )

    if args.store_model_answers:
        subprocess.run(
            judge_child_args(
                args, output_path(args), f"{args.model} post-trained model"
            ),
            check=True,
        )
    else:
        finalize_correctness_result(output_path(args))


def build_parser():
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=str, default="entity_questions")
    parser.add_argument("--data_dir", type=str, default="data/")

    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--max_model_len", type=int, default=2**13)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--phase_one_max_tokens", type=int, default=4096)
    parser.add_argument("--final_answer_max_tokens", type=int, default=128)
    parser.add_argument("--num_rollouts", type=int, default=128)
    parser.add_argument("--rollout_offset", type=int, default=0)
    parser.add_argument("--store_model_answers", type=str2bool, default=True)
    parser.add_argument("--few_shots", type=int, default=3)
    parser.add_argument("--enable_thinking", type=str2bool, default=False)
    parser.add_argument(
        "--reasoning_effort",
        choices=("low", "medium", "high"),
        default=None,
        help="Optional reasoning-effort setting passed to the chat template.",
    )
    parser.add_argument("--num_engines", type=int, default=get_world_size())
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--trust_remote_code", type=str2bool, default=True)
    parser.add_argument("--enable_expert_parallel", type=str2bool, default=False)
    parser.add_argument("--ray_address", type=str, default=None)

    parser.add_argument("--judge_model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--judge_max_model_len", type=int, default=8192)
    parser.add_argument("--judge_max_tokens", type=int, default=4096)
    parser.add_argument("--use_llm_as_judge", type=str2bool, default=False)
    parser.add_argument("--output_dir", type=str, default="results")

    parser.add_argument("--debug", action="store_true")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.dp_size = get_world_size()
    assert args.few_shots >= 0
    assert args.max_num_seqs > 0
    assert args.phase_one_max_tokens > 0
    assert args.final_answer_max_tokens > 0
    assert args.num_engines > 0
    assert args.tensor_parallel_size > 0
    assert args.rollout_offset >= 0

    main(args, parser)
