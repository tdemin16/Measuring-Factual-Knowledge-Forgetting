"""Correctness-only rollout artifacts and deterministic block merging."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.rollout_utils import merge_status_summaries


EVALUATION_KEYS = {
    "attempts",
    "discovered_attempt",
    "model_answer",
    "result",
}


def score_batch_answers(
    rollout_grid: list[list[Any]],
    dataset: list[dict[str, Any]],
    prompt_indices: list[tuple[int, int, int]],
    num_rollouts: int,
    result: dict[str, Any],
    judging_mode: str = "raw",
) -> list[int]:
    """Store exact-match bits from a generated batch without persisting answers."""
    from src.judge_utils import (
        answer_for_judging,
        greedy_label_is_correct,
        is_correct_greedy,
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
            answer = answers[rollout_index] if rollout_index < len(answers) else ""
            label = is_correct_greedy(
                answer_for_judging(answer, judging_mode),
                dataset[sample_index]["answer"],
                dataset[sample_index],
            )
            rollout_grid[sample_index][slot_index] = int(
                greedy_label_is_correct(label)
            )
        completed.append(prompt_index)
    return completed


def compact_samples(
    dataset: list[dict[str, Any]],
    correctness_by_sample: list[list[int]],
    num_rollouts: int,
    rollout_offset: int,
) -> list[dict[str, Any]]:
    """Build per-rollout correctness records with no generated answer text."""
    samples = []
    for sample, correctness in zip(dataset, correctness_by_sample):
        questions = sample.get("questions")
        expected = (
            len(questions) if isinstance(questions, list) else 1
        ) * num_rollouts
        if len(correctness) != expected or any(
            value not in (0, 1) for value in correctness
        ):
            raise ValueError("Cannot compact an incomplete correctness grid.")

        attempts = []
        for index, value in enumerate(correctness):
            attempts.append(
                {
                    "question_index": index // num_rollouts,
                    "answer_index": rollout_offset + index % num_rollouts,
                    "result": int(value),
                }
            )
        correct_attempt = next(
            (attempt for attempt in attempts if attempt["result"] == 1), None
        )
        compact = dict(sample)
        compact.update(
            {
                "result": int(correct_attempt is not None),
                "discovered_attempt": (
                    {
                        "question_index": correct_attempt["question_index"],
                        "answer_index": correct_attempt["answer_index"],
                    }
                    if correct_attempt is not None
                    else None
                ),
                "attempts": attempts,
            }
        )
        samples.append(compact)
    return samples


def is_complete_correctness_result(
    path: str | Path,
    num_rollouts: int,
    rollout_offset: int,
    *,
    defer_text_stops: bool | None = None,
) -> bool:
    """Return whether a finalized correctness-only artifact can be reused."""
    result_path = Path(path)
    if not result_path.is_file():
        return False
    with result_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    complete = (
        isinstance(payload.get("samples"), list)
        and payload.get("complete") is True
        and payload.get("stores_model_answers") is False
        and int(payload.get("num_rollouts", -1)) == num_rollouts
        and int(payload.get("rollout_offset", 0)) == rollout_offset
    )
    if not complete or defer_text_stops is None:
        return complete

    from src.judge_utils import answer_judging_mode

    policy = payload.get("generation_policy", {})
    mode = answer_judging_mode(policy)
    if (
        bool(policy.get("deferred_text_stops")) != defer_text_stops
        or payload.get("answer_judging", "raw") != mode
    ):
        raise ValueError(
            "The existing correctness-only artifact uses a different generation "
            "or judging policy. Choose a different output directory."
        )
    return True


def finalize_correctness_result(path: str | Path) -> None:
    """Atomically replace a resumable correctness grid with compact samples."""
    result_path = Path(path)
    with result_path.open("r", encoding="utf-8") as fp:
        generation = json.load(fp)
    correctness = generation.get("correctness_by_sample")
    if not isinstance(correctness, list):
        raise ValueError("Result has no resumable correctness grid.")
    if not generation.get("complete"):
        raise ValueError("Cannot finalize an incomplete correctness grid.")

    dataset = generation["dataset"]
    num_rollouts = int(generation["num_rollouts"])
    rollout_offset = int(generation.get("rollout_offset", 0))
    passthrough = {
        key: value
        for key, value in generation.items()
        if key not in ("dataset", "correctness_by_sample")
    }
    payload = {
        "samples": compact_samples(
            dataset, correctness, num_rollouts, rollout_offset
        ),
        **passthrough,
        "aggregation": "correct if any sampled answer is greedily matched",
        "judge_didnt_finish": 0,
        "stores_model_answers": False,
    }
    _atomic_json_dump(result_path, payload)


def _sample_without_evaluation(sample: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in sample.items() if key not in EVALUATION_KEYS}


def _compact_attempt(attempt: dict[str, Any]) -> dict[str, int]:
    return {
        "question_index": int(attempt["question_index"]),
        "answer_index": int(attempt["answer_index"]),
        "result": int(attempt["result"]),
    }


def merge_compact_rollout_blocks(
    prefix_path: str | Path,
    suffix_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Merge adjacent judged rollout blocks and strip all generated answer text."""
    with Path(prefix_path).open("r", encoding="utf-8") as fp:
        prefix = json.load(fp)
    with Path(suffix_path).open("r", encoding="utf-8") as fp:
        suffix = json.load(fp)

    prefix_count = int(prefix["num_rollouts"])
    prefix_offset = int(prefix.get("rollout_offset", 0))
    suffix_count = int(suffix["num_rollouts"])
    suffix_offset = int(suffix.get("rollout_offset", 0))
    if prefix_offset != 0 or suffix_offset != prefix_count:
        raise ValueError("Rollout blocks are not adjacent from offset zero.")
    for key in ("generation_policy", "few_shots"):
        if prefix.get(key) != suffix.get(key):
            raise ValueError(f"Rollout blocks disagree on {key}.")
    if prefix.get("answer_judging", "raw") != suffix.get("answer_judging", "raw"):
        raise ValueError("Rollout blocks disagree on answer_judging.")
    if len(prefix.get("samples", [])) != len(suffix.get("samples", [])):
        raise ValueError("Rollout blocks contain different sample counts.")

    merged_samples = []
    for prefix_sample, suffix_sample in zip(prefix["samples"], suffix["samples"]):
        prefix_core = _sample_without_evaluation(prefix_sample)
        suffix_core = _sample_without_evaluation(suffix_sample)
        if prefix_core != suffix_core:
            raise ValueError("Rollout blocks contain different dataset samples.")
        attempts = [
            _compact_attempt(attempt)
            for attempt in prefix_sample["attempts"] + suffix_sample["attempts"]
        ]
        attempts.sort(
            key=lambda attempt: (
                attempt["question_index"],
                attempt["answer_index"],
            )
        )
        correct_attempt = next(
            (attempt for attempt in attempts if attempt["result"] == 1), None
        )
        merged_sample = dict(prefix_core)
        merged_sample.update(
            {
                "result": int(correct_attempt is not None),
                "discovered_attempt": (
                    {
                        "question_index": correct_attempt["question_index"],
                        "answer_index": correct_attempt["answer_index"],
                    }
                    if correct_attempt is not None
                    else None
                ),
                "attempts": attempts,
            }
        )
        merged_samples.append(merged_sample)

    excluded = {
        "samples",
        "num_rollouts",
        "rollout_offset",
        "generation_status_summary",
        "didnt_finish",
        "judge_didnt_finish",
        "aggregation",
    }
    payload = {key: value for key, value in suffix.items() if key not in excluded}
    payload.update(
        {
            "samples": merged_samples,
            "num_rollouts": prefix_count + suffix_count,
            "rollout_offset": 0,
            "generation_status_summary": merge_status_summaries(
                prefix.get("generation_status_summary"),
                suffix.get("generation_status_summary"),
            ),
            "didnt_finish": int(prefix.get("didnt_finish", 0))
            + int(suffix.get("didnt_finish", 0)),
            "judge_didnt_finish": int(prefix.get("judge_didnt_finish", 0))
            + int(suffix.get("judge_didnt_finish", 0)),
            "aggregation": "correct if any sampled answer is greedily matched",
            "stores_model_answers": False,
            "rollout_blocks": [
                {"offset": prefix_offset, "num_rollouts": prefix_count},
                {"offset": suffix_offset, "num_rollouts": suffix_count},
            ],
        }
    )
    _atomic_json_dump(Path(output_path), payload)
    return payload


def _atomic_json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{path}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp)
    os.replace(tmp_path, path)
