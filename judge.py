import json
import os
from argparse import ArgumentParser

from src.common import load_model, process_input
from src.judge_utils import (
    flatten_questions_answers,
    greedy_label_is_correct,
    is_correct_greedy,
    postprocess_judge_results,
    prepare_judge_input,
    truncate_for_judge,
)
from src.utils import (
    format_status_box,
    gather_objects,
    get_rank,
    get_world_size,
    str2bool,
)


def write_judged_results(
    args,
    generation,
    flat_dataset,
    flat_answers,
    flat_indexes,
    results_by_index,
    judge_didnt_finish,
    aggregation,
):
    dataset = generation["dataset"]
    didnt_finish = generation["didnt_finish"]
    num_rollouts = generation["num_rollouts"]

    attempts_by_sample = [[] for _ in dataset]
    for index, (sample_index, question_index, answer_index) in enumerate(
        flat_indexes
    ):
        result, judge_label = results_by_index[index]
        greedy_label = is_correct_greedy(
            flat_answers[index],
            dataset[sample_index]["answer"],
            dataset[sample_index],
        )
        attempts_by_sample[sample_index].append(
            {
                "question_index": question_index,
                "question": flat_dataset[index]["question"],
                "answer_index": answer_index,
                "model_answer": flat_answers[index],
                "judge_label": judge_label,
                "greedy_label": greedy_label,
                "result": result,
            }
        )

    samples = []
    for sample, attempts in zip(dataset, attempts_by_sample):
        correct_attempt = next(
            (attempt for attempt in attempts if attempt["result"] == 1), None
        )
        result = 1 if correct_attempt is not None else 0
        discovered_attempt = (
            {
                "question_index": correct_attempt["question_index"],
                "answer_index": correct_attempt["answer_index"],
            }
            if correct_attempt is not None
            else None
        )
        model_answer = (
            correct_attempt["model_answer"]
            if correct_attempt is not None
            else attempts[-1]["model_answer"] if attempts else ""
        )

        result_sample = dict(sample)
        result_sample.update(
            {
                "model_answer": model_answer,
                "result": result,
                "discovered_attempt": discovered_attempt,
                "attempts": attempts,
            }
        )
        samples.append(result_sample)

    passthrough = {
        key: value
        for key, value in generation.items()
        if key
        not in (
            "dataset",
            "answers_by_sample",
            "didnt_finish",
            "generation_status_by_sample",
            "num_rollouts",
        )
    }
    tmp_path = f"{args.result_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "samples": samples,
                "didnt_finish": didnt_finish,
                "judge_didnt_finish": judge_didnt_finish,
                "num_rollouts": num_rollouts,
                **passthrough,
                "aggregation": aggregation,
            },
            fp,
        )
    os.replace(tmp_path, args.result_path)


def judge_main(args):
    with open(args.result_path, "r", encoding="utf-8") as fp:
        generation = json.load(fp)

    if args.rank == 0:
        print(
            format_status_box(
                f"Judging answers from {args.display_name} for {args.dataset}."
            )
        )

    dataset = generation["dataset"]
    answers_by_sample = generation["answers_by_sample"]
    num_rollouts = generation["num_rollouts"]
    if "generation_policy" not in generation:
        raise ValueError("Cannot judge a trajectory without a generation policy.")
    flat_dataset, flat_answers, flat_indexes = flatten_questions_answers(
        dataset,
        answers_by_sample,
        num_rollouts,
    )

    if not args.use_llm_as_judge:
        if args.rank != 0:
            return

        results_by_index = {}
        for index, (sample_index, _, _) in enumerate(flat_indexes):
            # TODO: Handle numbers and other stuff for ikp
            greedy_label = is_correct_greedy(
                flat_answers[index],
                dataset[sample_index]["answer"],
                dataset[sample_index],
            )
            results_by_index[index] = (
                int(greedy_label_is_correct(greedy_label)),
                greedy_label,
            )

        write_judged_results(
            args,
            generation,
            flat_dataset,
            flat_answers,
            flat_indexes,
            results_by_index,
            judge_didnt_finish=0,
            aggregation="correct if any sampled answer is greedily matched",
        )
        return

    model, tokenizer, sampling_params, _ = load_model(
        args.judge_model,
        args.judge_max_model_len,
        is_judge=True,
        data_parallel_size=args.dp_size,
        distributed_executor_backend="external_launcher",
        trust_remote_code=args.trust_remote_code,
        enable_expert_parallel=args.enable_expert_parallel,
    )
    sampling_params.max_tokens = args.judge_max_tokens

    truncated_answers = [
        truncate_for_judge(
            answer, tokenizer, args.judge_max_model_len - args.judge_max_tokens
        )
        for answer in flat_answers
    ]

    judge_input = prepare_judge_input(
        tokenizer, flat_dataset, truncated_answers
    )

    local_judge_input_with_idx = [
        (index, prompt)
        for index, prompt in enumerate(judge_input)
        if index % args.dp_size == args.rank
    ]
    local_judge_input = [prompt for _, prompt in local_judge_input_with_idx]

    if local_judge_input:
        local_outputs, local_didnt_finish = process_input(
            model, local_judge_input, sampling_params
        )
        local_decisions = [
            outputs[0] if outputs else "" for outputs in local_outputs
        ]
    else:
        local_decisions, local_didnt_finish = [], 0

    local_results, local_labels = postprocess_judge_results(local_decisions)
    local_result = {
        index: (result, label)
        for (index, _), result, label in zip(
            local_judge_input_with_idx, local_results, local_labels
        )
    }

    gathered = gather_objects(
        {"results": local_result, "didnt_finish": local_didnt_finish}
    )
    if args.rank != 0:
        return

    results_by_index = {}
    judge_didnt_finish = 0
    for payload in gathered:
        results_by_index.update(payload["results"])
        judge_didnt_finish += payload["didnt_finish"]

    write_judged_results(
        args,
        generation,
        flat_dataset,
        flat_answers,
        flat_indexes,
        results_by_index,
        judge_didnt_finish,
        aggregation="correct if any sampled answer is judged correct",
    )


def build_parser():
    parser = ArgumentParser()
    parser.add_argument("--result_path", type=str, required=True)
    parser.add_argument("--display_name", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--judge_model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--judge_max_model_len", type=int, default=2**13)
    parser.add_argument("--judge_max_tokens", type=int, default=4096)
    parser.add_argument("--use_llm_as_judge", type=str2bool, default=True)
    parser.add_argument("--trust_remote_code", type=str2bool, default=True)
    parser.add_argument("--enable_expert_parallel", type=str2bool, default=False)
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.dp_size = get_world_size()
    args.rank = get_rank()

    judge_main(args)
