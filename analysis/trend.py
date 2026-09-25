from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import groupby
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

# ``python analysis/trend.py`` puts ``analysis/`` (rather than the repository
# root) on ``sys.path``.  Add the root before importing the shared package so
# direct-script and ``python -m analysis.trend`` execution use the same
# registry and helpers.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.utils import (
    K2_CHECKPOINT_LABELS,
    exact_match_attempt_count,
    load_results,
    mtfkp_k,
    pct,
    representative_attempt,
    require_compatible_generation_policies,
)
from analysis.utils import (
    result_paths_from_directory as shared_result_paths_from_directory,
)

DEFAULT_DIRECTORY = "results/results_olmo_checkpoints/entity_questions"
OUTPUT_FILENAME = "trend.json"
NUMBERED_RESULT_RE = re.compile(r"(?:^|__|-)(\d+)(?:$|\.)")
BASE_MODEL_RE = re.compile(
    r"(?:^|[-_/])(?:base|1025)(?:$|[-_/])", re.IGNORECASE
)
SFT_MODEL_RE = re.compile(r"(?:^|[-_/])sft(?:$|[-_/])", re.IGNORECASE)
DPO_MODEL_RE = re.compile(r"(?:^|[-_/])dpo(?:$|[-_/])", re.IGNORECASE)
THINK_MODEL_RE = re.compile(r"(?:^|[-_/])think(?:$|[-_/])", re.IGNORECASE)
SMOLLM3_4K_TO_32K_RE = re.compile(
    r"(?:^|[-_/])lc-4k-to-32k-step-(\d+)(?:$|[-_/])",
    re.IGNORECASE,
)
SMOLLM3_32K_TO_64K_RE = re.compile(
    r"(?:^|[-_/])lc-32k-to-64k-step-(\d+)(?:$|[-_/])",
    re.IGNORECASE,
)
SMOLLM3_MID_TRAINING_RE = re.compile(
    r"(?:^|[-_/])it-mid-training(?:$|[-_/])", re.IGNORECASE
)
SMOLLM3_SFT_RE = re.compile(
    r"(?:^|[-_/])it-sft(?:$|[-_/])", re.IGNORECASE
)
SMOLLM3_APO_SOUP_RE = re.compile(
    r"(?:^|[-_/])it-soup-apo(?:$|[-_/])", re.IGNORECASE
)
SMOLLM3_LC_EXPERT_RE = re.compile(
    r"(?:^|[-_/])it-lc-expert(?:$|[-_/])", re.IGNORECASE
)
K2_LIKE_NAME_RE = re.compile(r"^(?:main|mid(?:_|$)|rl(?:_|$)|sft(?:_|$))")
DISPLAY_NAMES = {
    "allenai__Olmo-3-1025-7B": "Base",
    "allenai__Olmo-3-7B-Think-SFT": "SFT",
    "allenai__Olmo-3-7B-Think-DPO": "DPO",
    "allenai__Olmo-3-7B-Think": "Olmo-3-7B-Think",
    "HuggingFaceTB__SmolLM3-3B": "SmolLM3-3B",
    "HuggingFaceTB__SmolLM3-3B-Think": "SmolLM3-3B-Think",
}
FACT_IDENTITY_FIELDS = (
    "id",
    "index",
    "question",
    "questions",
    "answer",
    "domain",
    "answer_type",
    "tier",
    "source_type",
)


def result_name_from_path(path: Path) -> str:
    return (
        path.name.removesuffix(".json")
        .removesuffix(".post_trained")
        .removesuffix(".base")
        .removesuffix(".fine_tuned")
    )


def checkpoint_number_from_path(path: Path) -> int | None:
    match = NUMBERED_RESULT_RE.search(result_name_from_path(path))
    if match is not None:
        return int(match.group(1))

    return None


def is_base_model_path(path: Path) -> bool:
    return (
        checkpoint_number_from_path(path) is None
        and BASE_MODEL_RE.search(result_name_from_path(path)) is not None
    )


def smollm3_checkpoint_sort_key(name: str) -> tuple[int, int] | None:
    """Return the chronological order for named SmolLM3 training phases."""
    for phase, pattern in (
        (1, SMOLLM3_4K_TO_32K_RE),
        (2, SMOLLM3_32K_TO_64K_RE),
    ):
        match = pattern.search(name)
        if match is not None:
            return (phase, int(match.group(1)))

    for phase, pattern in (
        (3, SMOLLM3_MID_TRAINING_RE),
        (4, SMOLLM3_SFT_RE),
        (5, SMOLLM3_APO_SOUP_RE),
        (6, SMOLLM3_LC_EXPERT_RE),
    ):
        if pattern.search(name) is not None:
            return (phase, 0)

    return None


def k2_checkpoint_sort_key(name: str) -> tuple[int, int] | None:
    """Return the chronological order for an exact K2 checkpoint label.

    K2 labels are deliberately validated here instead of falling through to
    lexical ordering.  A directory containing a typo such as ``sft_3_1000``
    should fail loudly rather than silently changing the trajectory.
    """
    if name in K2_CHECKPOINT_LABELS:
        # The shared exact contract defines chronology.  Keep a two-component
        # key for compatibility with the other family sort helpers while
        # avoiding a second, drift-prone K2 label/rank table here.
        return (K2_CHECKPOINT_LABELS.index(name), 0)
    if K2_LIKE_NAME_RE.match(name) is not None:
        raise ValueError(f"Unknown K2 checkpoint name: {name!r}")
    return None


def olmo_checkpoint_sort_key(
    name: str, checkpoint: int | None
) -> tuple[int, int] | None:
    """Return the chronological order for Olmo training phases."""
    if SFT_MODEL_RE.search(name) is not None:
        return (3, checkpoint or 0)
    if DPO_MODEL_RE.search(name) is not None:
        return (4, checkpoint or 0)
    if THINK_MODEL_RE.search(name) is not None:
        return (7, checkpoint or 0)
    if checkpoint is not None:
        if checkpoint == 1000:
            return (1, checkpoint)
        if checkpoint >= 5000:
            return (2, checkpoint)
        if checkpoint == 25:
            return (5, checkpoint)
        return (6, checkpoint)

    return None


def checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    name = result_name_from_path(path)
    checkpoint = checkpoint_number_from_path(path)
    if k2_key := k2_checkpoint_sort_key(name):
        return (*k2_key, str(path))
    if is_base_model_path(path):
        return (0, 0, str(path))
    if smollm3_key := smollm3_checkpoint_sort_key(name):
        return (*smollm3_key, str(path))
    if olmo_key := olmo_checkpoint_sort_key(name, checkpoint):
        return (*olmo_key, str(path))
    return (8, 0, str(path))


def checkpoint_name_from_path(path: Path) -> str:
    name = result_name_from_path(path)
    return DISPLAY_NAMES.get(name, name)


def discover_result_paths(directory: Path) -> list[Path]:
    paths = shared_result_paths_from_directory(directory, OUTPUT_FILENAME)
    seen_k2: dict[tuple[int, int], Path] = {}
    for path in paths:
        name = result_name_from_path(path)
        k2_key = k2_checkpoint_sort_key(name)
        if k2_key is None:
            continue
        previous = seen_k2.get(k2_key)
        if previous is not None:
            raise ValueError(
                "Duplicate K2 checkpoint label "
                f"{name!r}: {previous.name!r} and {path.name!r}"
            )
        seen_k2[k2_key] = path

    return sorted(paths, key=checkpoint_sort_key)


def trend_directories(root: Path) -> dict[Path, list[Path]]:
    """
    recursively discovers directories containing multiple json files

    return a dictionary mapping a directory to all .json experiments files
    """
    matches = {}
    for directory in sorted(
        (root, *(path for path in root.rglob("*") if path.is_dir()))
    ):
        paths = discover_result_paths(directory)
        if len(paths) >= 2:
            matches[directory] = paths
    return matches


def load_checkpoint(path: Path) -> dict[str, Any]:
    # load and normalize experiment
    _, data, payload = load_results(path)
    return {
        "name": checkpoint_name_from_path(path),
        "checkpoint": checkpoint_number_from_path(path),
        "path": str(path),
        "data": data,
        "payload": payload,
        "scores": [exact_match_attempt_count(sample) for sample in data],
        "samples_per_question": mtfkp_k(payload, data),
    }


def validate_checkpoints(checkpoints: list[dict[str, Any]]) -> tuple[int, int]:
    if len(checkpoints) < 2:
        raise ValueError(
            "Need at least 2 checkpoint result files to compute a trend"
        )
    require_compatible_generation_policies(
        [
            (checkpoint["path"], checkpoint["payload"])
            for checkpoint in checkpoints
        ]
    )

    fact_count = len(checkpoints[0]["scores"])
    samples_per_question = checkpoints[0]["samples_per_question"]
    reference = checkpoints[0]
    for checkpoint in checkpoints:
        # check that the number of samples is the same for all experiments
        if len(checkpoint["scores"]) != fact_count:
            raise ValueError(
                "Result lengths differ: "
                f"{checkpoint['path']} has {len(checkpoint['scores'])}, "
                f"expected {fact_count}"
            )

        # make sure that the number of rollouts is the same for every experiment
        if checkpoint["samples_per_question"] != samples_per_question:
            raise ValueError(
                "samples_per_question differs across checkpoints: "
                f"{checkpoint['path']} has {checkpoint['samples_per_question']}, "
                f"expected {samples_per_question}"
            )

        for fact_index, (reference_sample, sample) in enumerate(
            zip(reference["data"], checkpoint["data"])
        ):
            for field in FACT_IDENTITY_FIELDS:
                if field not in reference_sample and field not in sample:
                    continue
                if reference_sample.get(field) != sample.get(field):
                    raise ValueError(
                        "Fact identity/order differs across checkpoints: "
                        f"{checkpoint['path']} fact {fact_index} field "
                        f"{field!r} is {sample.get(field)!r}, but "
                        f"{reference['path']} has "
                        f"{reference_sample.get(field)!r}"
                    )

    return fact_count, samples_per_question


def ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def build_avg_trend_at_k(
    checkpoints: list[dict[str, Any]],
    fact_count: int,
    samples_per_question: int,
) -> dict[str, Any]:
    """
    build trends for each threshold k

    for each k value, stores how many samples are correct@k at each checkpoint
    """

    accuracy: dict[str, list[float]] = {}
    correct_counts: dict[str, list[int]] = {}

    for k in range(1, samples_per_question + 1):
        key = str(k)
        correct_counts[key] = [
            sum(1 for score in checkpoint["scores"] if score >= k)
            for checkpoint in checkpoints
        ]
        accuracy[key] = [
            ratio(count, fact_count) for count in correct_counts[key]
        ]

    return {
        "accuracy": accuracy,
        "correct_counts": correct_counts,
    }


def build_avg_trend(
    checkpoints: list[dict[str, Any]],
    samples_per_question: int,
) -> dict[str, list[float]]:
    means = []
    stds = []
    count_means = []
    count_stds = []

    for checkpoint in checkpoints:
        rates = [score / samples_per_question for score in checkpoint["scores"]]
        means.append(mean(rates) if rates else 0.0)
        stds.append(pstdev(rates) if len(rates) > 1 else 0.0)
        count_means.append(
            mean(checkpoint["scores"]) if checkpoint["scores"] else 0.0
        )
        count_stds.append(
            pstdev(checkpoint["scores"])
            if len(checkpoint["scores"]) > 1
            else 0.0
        )

    return {
        "mean": means,
        "std": stds,
        "correct_rollout_count_mean": count_means,
        "correct_rollout_count_std": count_stds,
    }


def build_hamming_trend_at_k(
    checkpoints: list[dict[str, Any]],
    samples_per_question: int,
) -> dict[str, Any]:
    distances: dict[str, list[int]] = {}
    normalized_distances: dict[str, list[float]] = {}
    fact_count = len(checkpoints[0]["scores"]) if checkpoints else 0

    for k in range(1, samples_per_question + 1):
        key = str(k)
        distances[key] = []
        normalized_distances[key] = []

        binary_vectors = [
            [score >= k for score in checkpoint["scores"]]
            for checkpoint in checkpoints
        ]
        for current, next_vector in zip(binary_vectors, binary_vectors[1:]):
            distance = sum(
                1
                for current_value, next_value in zip(current, next_vector)
                if current_value != next_value
            )
            distances[key].append(distance)
            normalized_distances[key].append(ratio(distance, fact_count))

    return {
        "distances": distances,
        "normalized_distances": normalized_distances,
    }


def any_at_max(checkpoints: list[dict[str, Any]]) -> list[list[int]]:
    return [
        [int(score > 0) for score in checkpoint["scores"]]
        for checkpoint in checkpoints
    ]


def first_derivatives(checkpoints: list[dict[str, Any]]) -> list[list[int]]:
    return [
        [
            next_score - current_score
            for current_score, next_score in zip(
                current["scores"], next_checkpoint["scores"]
            )
        ]
        for current, next_checkpoint in zip(checkpoints, checkpoints[1:])
    ]


def second_derivatives(first: list[list[int]]) -> list[list[int]]:
    return [
        [
            next_delta - current_delta
            for current_delta, next_delta in zip(current, next_first)
        ]
        for current, next_first in zip(first, first[1:])
    ]


def flatten(values: list[list[int]]) -> list[int]:
    return [value for row in values for value in row]


def summarize_derivatives(values: list[list[int]]) -> dict[str, Any]:
    flat = flatten(values)
    return {
        "mean": mean(flat) if flat else 0.0,
        "mean_absolute": mean([abs(value) for value in flat]) if flat else 0.0,
        "per_step_mean": [mean(row) if row else 0.0 for row in values],
        "per_step_std": [
            pstdev(row) if len(row) > 1 else 0.0 for row in values
        ],
    }


def monotonicity_score(deltas: list[int]) -> float:
    total_absolute_change = sum(abs(delta) for delta in deltas)
    if total_absolute_change == 0:
        return 1.0
    return abs(sum(deltas)) / total_absolute_change


def is_monotonic(deltas: list[int]) -> bool:
    has_improvement = any(delta > 0 for delta in deltas)
    has_regression = any(delta < 0 for delta in deltas)
    return not (has_improvement and has_regression)


def deltas_by_fact(first: list[list[int]]) -> list[list[int]]:
    if not first:
        return []

    return [
        [row[fact_index] for row in first]
        for fact_index in range(len(first[0]))
    ]


def fact_monotonicity_distribution(first: list[list[int]]) -> dict[str, Any]:
    fact_deltas = deltas_by_fact(first)
    flat = flatten(first)
    total = len(fact_deltas)
    monotonic = sum(1 for deltas in fact_deltas if is_monotonic(deltas))
    non_monotonic = total - monotonic

    return {
        "total_facts": total,
        "monotonic": monotonic,
        "non_monotonic": non_monotonic,
        "monotonic_fraction": ratio(monotonic, total),
        "non_monotonic_fraction": ratio(non_monotonic, total),
        "monotonicity_score": monotonicity_score(flat),
        "mean_per_fact_monotonicity_score": (
            mean([monotonicity_score(deltas) for deltas in fact_deltas])
            if fact_deltas
            else 0.0
        ),
    }


def score_changes_distribution(first: list[list[int]]) -> dict[str, Any]:
    flat = flatten(first)
    total = len(flat)

    improved = sum(1 for delta in flat if delta > 0)
    worsened = sum(1 for delta in flat if delta < 0)
    unchanged = sum(1 for delta in flat if delta == 0)

    return {
        "total_changes": total,
        "improved_fraction": ratio(improved, total),
        "worsened_fraction": ratio(worsened, total),
        "unchanged_fraction": ratio(unchanged, total),
        "improved": improved,
        "worsened": worsened,
        "unchanged": unchanged,
        "mean_change": mean(flat) if flat else 0.0,
        "mean_absolute_change": (
            mean([abs(delta) for delta in flat]) if flat else 0.0
        ),
    }


def sample_field(sample: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = sample.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def sample_question(sample: dict[str, Any]) -> str:
    question = sample_field(sample, "question", "judge_question")
    if question:
        return question

    questions = sample.get("questions")
    if isinstance(questions, list) and questions:
        return str(questions[0])
    return ""


def sample_correct_answer(sample: dict[str, Any]) -> str:
    return sample_field(sample, "answer", "judge_correct_answer")


def checkpoint_sample(
    checkpoints: list[dict[str, Any]],
    checkpoint_index: int,
    fact_index: int,
) -> dict[str, Any]:
    data = checkpoints[checkpoint_index]["data"]
    if fact_index >= len(data):
        return {}
    return data[fact_index]


def oblivion_answer_record(
    checkpoints: list[dict[str, Any]],
    fact_index: int,
    checkpoint_index: int,
    exact_match: bool,
) -> dict[str, Any]:
    sample = checkpoint_sample(checkpoints, checkpoint_index, fact_index)
    attempt = representative_attempt(sample, exact_match)
    return {
        "checkpoint_index": checkpoint_index,
        "checkpoint": checkpoints[checkpoint_index]["name"],
        "model_answer": sample_field(attempt, "model_answer"),
        "greedy_label": sample_field(attempt, "greedy_label"),
    }


def oblivion_episode_record(
    checkpoints: list[dict[str, Any]],
    fact_index: int,
    timeline: list[int],
    previous_correct_index: int,
    wrong_index: int,
    trailing_correct_index: int,
    oblivion_length: int,
    correct_rollouts_after_oblivion: int,
) -> dict[str, Any]:
    previous_sample = checkpoint_sample(
        checkpoints, previous_correct_index, fact_index
    )
    wrong_sample = checkpoint_sample(checkpoints, wrong_index, fact_index)
    trailing_sample = checkpoint_sample(
        checkpoints, trailing_correct_index, fact_index
    )

    return {
        "fact_index": fact_index,
        "oblivion_time": oblivion_length,
        "correct_rollouts_after_oblivion": correct_rollouts_after_oblivion,
        "timeline": timeline,
        "question": (
            sample_question(previous_sample)
            or sample_question(wrong_sample)
            or sample_question(trailing_sample)
        ),
        "correct_answer": (
            sample_correct_answer(previous_sample)
            or sample_correct_answer(wrong_sample)
            or sample_correct_answer(trailing_sample)
        ),
        "previous_correct": oblivion_answer_record(
            checkpoints, fact_index, previous_correct_index, exact_match=True
        ),
        "wrong": oblivion_answer_record(
            checkpoints, fact_index, wrong_index, exact_match=False
        ),
        "trailing_correct": oblivion_answer_record(
            checkpoints, fact_index, trailing_correct_index, exact_match=True
        ),
    }


def oblivion_time(checkpoints: list[dict[str, Any]]) -> dict[str, Any]:
    # get facts recalled at least once
    knows = any_at_max(checkpoints)

    # reshape so that [CHECKPOINTS, FACTS] -> [FACTS, CHECKPOINTS]
    knows = deltas_by_fact(knows)

    oblivion_times: list[int] = []
    oblivion_times_buckets: list[int] = [0] * (len(checkpoints) - 1)
    correct_rollouts_after_oblivion: list[int] = []
    correct_rollouts_after_oblivion_bucket_values: list[list[int]] = [
        [] for _ in range(len(checkpoints) - 1)
    ]
    trailing_correct_group_length_bucket_values: list[list[int]] = [
        [] for _ in range(len(checkpoints) - 1)
    ]
    episodes: list[dict[str, Any]] = []
    samples_with_oblivion_time = 0
    for fact_index, fact in enumerate(knows):
        # group predictions [1, 1, 0, 0, 0, 1] -> [{count: 2, value: 1}, ...]
        groups = []
        start = 0
        for value, group in groupby(fact):
            count = sum(1 for _ in group)
            groups.append(
                {
                    "start": start,
                    "end": start + count - 1,
                    "count": count,
                    "value": value,
                }
            )
            start += count

        has_oblivion_time = False
        # store the length of 0s sequence when it is preceded and followed by 1
        for previous, current, next_group in zip(
            groups, groups[1:], groups[2:]
        ):
            if not (
                previous["value"] == 1
                and current["value"] == 0
                and next_group["value"] == 1
            ):
                continue

            has_oblivion_time = True
            oblivion_length = current["count"]
            trailing_correct_index = current["end"] + 1
            trailing_correct_group_length = next_group["count"]
            correct_rollouts = checkpoints[trailing_correct_index]["scores"][
                fact_index
            ]
            oblivion_times.append(oblivion_length)
            oblivion_times_buckets[oblivion_length - 1] += 1
            correct_rollouts_after_oblivion.append(correct_rollouts)
            correct_rollouts_after_oblivion_bucket_values[
                oblivion_length - 1
            ].append(correct_rollouts)
            trailing_correct_group_length_bucket_values[
                oblivion_length - 1
            ].append(trailing_correct_group_length)
            episodes.append(
                oblivion_episode_record(
                    checkpoints=checkpoints,
                    fact_index=fact_index,
                    timeline=fact,
                    previous_correct_index=current["start"] - 1,
                    wrong_index=current["start"],
                    trailing_correct_index=trailing_correct_index,
                    oblivion_length=oblivion_length,
                    correct_rollouts_after_oblivion=correct_rollouts,
                )
            )

        if has_oblivion_time:
            samples_with_oblivion_time += 1

    if not oblivion_times:
        return {
            "avg_oblivion_time": 0.0,
            "max_oblivion_time": 0.0,
            "mean_correct_rollouts_after_oblivion": 0.0,
            "std_correct_rollouts_after_oblivion": 0.0,
            "max_correct_rollouts_after_oblivion": 0.0,
            "correct_rollouts_after_oblivion_bucket_mean": [
                0.0 for _ in oblivion_times_buckets
            ],
            "correct_rollouts_after_oblivion_bucket_std": [
                0.0 for _ in oblivion_times_buckets
            ],
            "trailing_correct_group_length_bucket_mean": [
                0.0 for _ in oblivion_times_buckets
            ],
            "trailing_correct_group_length_bucket_std": [
                0.0 for _ in oblivion_times_buckets
            ],
            "top_oblivion_facts": [],
            "oblivion_times_buckets": oblivion_times_buckets,
            "samples_with_oblivion_time": samples_with_oblivion_time,
        }

    top_episodes = sorted(
        episodes,
        key=lambda episode: (
            -episode["oblivion_time"],
            episode["fact_index"],
            episode["wrong"]["checkpoint_index"],
        ),
    )[:5]
    correct_rollouts_after_oblivion_bucket_mean = [
        float(mean(values)) if values else 0.0
        for values in correct_rollouts_after_oblivion_bucket_values
    ]
    correct_rollouts_after_oblivion_bucket_std = [
        float(pstdev(values)) if len(values) > 1 else 0.0
        for values in correct_rollouts_after_oblivion_bucket_values
    ]
    trailing_correct_group_length_bucket_mean = [
        float(mean(values)) if values else 0.0
        for values in trailing_correct_group_length_bucket_values
    ]
    trailing_correct_group_length_bucket_std = [
        float(pstdev(values)) if len(values) > 1 else 0.0
        for values in trailing_correct_group_length_bucket_values
    ]

    return {
        "avg_oblivion_time": float(mean(oblivion_times)),
        "max_oblivion_time": float(max(oblivion_times)),
        "mean_correct_rollouts_after_oblivion": float(
            mean(correct_rollouts_after_oblivion)
        ),
        "std_correct_rollouts_after_oblivion": float(
            pstdev(correct_rollouts_after_oblivion)
            if len(correct_rollouts_after_oblivion) > 1
            else 0.0
        ),
        "max_correct_rollouts_after_oblivion": float(
            max(correct_rollouts_after_oblivion)
        ),
        "correct_rollouts_after_oblivion_bucket_mean": (
            correct_rollouts_after_oblivion_bucket_mean
        ),
        "correct_rollouts_after_oblivion_bucket_std": (
            correct_rollouts_after_oblivion_bucket_std
        ),
        "trailing_correct_group_length_bucket_mean": (
            trailing_correct_group_length_bucket_mean
        ),
        "trailing_correct_group_length_bucket_std": (
            trailing_correct_group_length_bucket_std
        ),
        "top_oblivion_facts": top_episodes,
        "oblivion_times_buckets": oblivion_times_buckets,
        "samples_with_oblivion_time": samples_with_oblivion_time,
    }


def build_checkpoint_summaries(
    checkpoints: list[dict[str, Any]],
    fact_count: int,
    samples_per_question: int,
) -> list[dict[str, Any]]:
    """
    summarize each checkpoint

    return a dictionary reporting experiment metadata, number of samples, number of rollouts,
    accuracy, avg. correct rollouts, number of samples that are correct at least once.
    """
    summaries = []
    for checkpoint in checkpoints:
        score_mean = mean(checkpoint["scores"]) if checkpoint["scores"] else 0.0
        summaries.append(
            {
                "name": checkpoint["name"],
                "checkpoint": checkpoint["checkpoint"],
                "file": checkpoint["path"],
                "total": fact_count,
                "samples_per_question": checkpoint["samples_per_question"],
                "avg_accuracy": score_mean / samples_per_question,
                "avg_correct_rollouts": score_mean,
                "correct_at_least_1": sum(
                    1 for score in checkpoint["scores"] if score >= 1
                ),
            }
        )
    return summaries


def build_correct_facts_by_model(
    checkpoints: list[dict[str, Any]],
) -> dict[str, list[int]]:
    return {
        checkpoint["name"]: [int(score >= 1) for score in checkpoint["scores"]]
        for checkpoint in checkpoints
    }


def build_fact_accuracies(
    checkpoints: list[dict[str, Any]],
    samples_per_question: int,
) -> dict[str, Any]:
    fact_count = len(checkpoints[0]["scores"]) if checkpoints else 0
    return {
        "facts": [
            [
                checkpoint["scores"][fact_index] / samples_per_question
                for checkpoint in checkpoints
            ]
            for fact_index in range(fact_count)
        ],
    }


def trend(directory: Path, paths: list[Path] | None = None) -> dict[str, Any]:
    if paths is None:
        paths = discover_result_paths(directory)
    if not paths:
        raise FileNotFoundError(f"No mtfkp result files found in {directory}")

    # load all checkpoints safely and normalize
    checkpoints = [load_checkpoint(path) for path in paths]

    # make sure all checkpoints match
    fact_count, samples_per_question = validate_checkpoints(checkpoints)

    first = first_derivatives(checkpoints)
    second = second_derivatives(first)
    checkpoint_labels = [checkpoint["name"] for checkpoint in checkpoints]
    transition_labels = [
        f"{current}->{next_checkpoint}"
        for current, next_checkpoint in zip(
            checkpoint_labels, checkpoint_labels[1:]
        )
    ]

    return {
        "run_type": "mtfkp_trend",
        "generation_policy": checkpoints[0]["payload"]["generation_policy"],
        "evaluation": "exact_match",
        "directory": str(directory),
        "total_checkpoints": len(checkpoints),
        "total_facts": fact_count,
        "samples_per_question": samples_per_question,
        "checkpoint_labels": checkpoint_labels,
        "transition_labels": transition_labels,
        "checkpoints": build_checkpoint_summaries(
            checkpoints, fact_count, samples_per_question
        ),
        "avg_trend_at_k": build_avg_trend_at_k(
            checkpoints, fact_count, samples_per_question
        ),
        "hamming_trend_at_k": build_hamming_trend_at_k(
            checkpoints, samples_per_question
        ),
        "avg_trend": build_avg_trend(checkpoints, samples_per_question),
        "collapsed_trend": summarize_derivatives(first),
        "collapsed_instability": summarize_derivatives(second),
        "score_changes_distribution": score_changes_distribution(first),
        "oblivion_time": oblivion_time(checkpoints),
        "fact_monotonicity_distribution": fact_monotonicity_distribution(first),
        "correct_facts_by_model": build_correct_facts_by_model(checkpoints),
        "fact_accuracies": build_fact_accuracies(
            checkpoints, samples_per_question
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute checkpoint trends for multiple .mtfkp result JSON files "
            "from the same training run."
        )
    )
    parser.add_argument(
        "--directory", nargs="?", default=DEFAULT_DIRECTORY, type=Path
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output JSON path. Defaults to --directory/{OUTPUT_FILENAME}.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "Recursively search --directory for checkpoint result directories and "
            f"write {OUTPUT_FILENAME} into each matching directory."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.all:
        if args.output is not None:
            raise ValueError("--output cannot be used with --all")

        # get directories containing experiments
        # {path/to/exps: [exp1.json, exp2.json...]}
        all_paths = trend_directories(args.directory)
        if not all_paths:
            raise FileNotFoundError(
                f"No mtfkp trend result directories found under {args.directory}"
            )

        for directory, paths in all_paths.items():
            print()
            print(f"{directory}")
            print("-" * len(str(directory)))
            write_trend(directory, paths)
        return

    output_path = args.output or args.directory / OUTPUT_FILENAME
    write_trend(args.directory, output_path=output_path)


def abbreviate_text(value: str, limit: int = 500) -> str:
    value = " ".join(str(value).split())
    if len(value) <= limit:
        return value
    return f"{value[: limit - 3]}..."


def print_oblivion_examples(analysis: dict[str, Any]) -> None:
    examples = analysis["oblivion_time"].get("top_oblivion_facts", [])
    if not examples:
        print("No recalled-after-oblivion facts found.")
        return

    print("Top oblivion-time facts:")
    for rank, episode in enumerate(examples, start=1):
        print(
            f"{rank}. fact_index={episode['fact_index']} "
            f"oblivion_time={episode['oblivion_time']} "
            f"correct_rollouts_after_oblivion="
            f"{episode['correct_rollouts_after_oblivion']} "
            f"timeline={episode['timeline']}"
        )
        print(f"   Question: {episode['question']}")
        print(f"   Ground truth: {episode['correct_answer']}")
        for label in ("previous_correct", "wrong", "trailing_correct"):
            answer = episode[label]
            print(
                f"   {label} [{answer['checkpoint']}]: "
                f"{abbreviate_text(answer['model_answer'])}"
            )


def write_trend(
    directory: Path,
    paths: list[Path] | None = None,
    output_path: Path | None = None,
) -> None:
    output_path = output_path or directory / OUTPUT_FILENAME
    analysis = trend(directory, paths)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(analysis, fp, indent=2)

    distribution = analysis["score_changes_distribution"]
    print(
        f"Loaded {analysis['total_checkpoints']} checkpoints, "
        f"{analysis['total_facts']} facts, K={analysis['samples_per_question']}."
    )
    print(
        "Final avg accuracy: "
        f"{analysis['avg_trend']['mean'][-1]:.4f}; "
        f"improved={pct(distribution['improved'], distribution['total_changes'])}, "
        f"worsened={pct(distribution['worsened'], distribution['total_changes'])}, "
        f"unchanged={pct(distribution['unchanged'], distribution['total_changes'])}."
    )
    print_oblivion_examples(analysis)
    print(f"Wrote analysis to {output_path}")


if __name__ == "__main__":
    main()
