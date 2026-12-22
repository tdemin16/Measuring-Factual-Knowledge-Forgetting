"""Select reproducible, provenance-rich cohorts for the targeted audit.

The endpoint cohorts follow the checked-in knowledge-recovery source manifest
and its first-128-rollout certified-loss calculation.  Trajectory cohorts use
the checkpoint order recorded in each ``trend.json``.  This module selects
answer occurrences only; it never regenerates model outputs or sends judge
requests.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
ENDPOINT_MANIFEST = Path(
    "results/knowledge_recovery_scaling/knowledge_recovery_scaling.json"
)
PREFIX_ROLLOUTS = 128
ENDPOINT_ALPHA = 0.025
LOSS_THRESHOLD_BITS = 1.0
DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_SEED = 42
COHORTS = ("forgotten_facts", "forget_and_reappear")
QWEN_RERUN_COHORTS = ("forgotten_facts",)
QWEN_RERUN_MODEL_KEY = "qwen3_5_35b_a3b"
QWEN_RERUN_ANSWER_ROOT = Path(
    "results/results_knowledge_recovery_scaling_deferred_stops/answers_128"
)
QWEN_RERUN_FILENAME = "Qwen__Qwen3.5-35B-A3B-Think.post_trained.json"
RERUN_MATCHED_SETTINGS = ("generation_policy", "few_shots", "enable_thinking")
# Re-run policy keys allowed to differ from the count source: the deferred
# stop fix changes only where plain-text stops apply, not the sampling setup.
RERUN_ALLOWED_POLICY_EXTRAS = frozenset({"deferred_text_stops"})
ELIGIBLE_GREEDY_LABELS = frozenset({"no", "tr"})
DATASET_KEYS = {
    "EntityQuestions": "entity_questions",
    "SimpleQA Verified": "simpleqa_verified",
    "IKP": "ikp",
}
MODEL_KEYS = {
    "Olmo-3-7B": "olmo_3_7b",
    "SmolLM3-3B": "smollm3_3b",
    "Qwen3.5-35B-A3B": "qwen3_5_35b_a3b",
}
TRAJECTORY_ROOTS = (
    ("Olmo-3-7B", "results/results_olmo_checkpoints"),
    ("SmolLM3-3B", "results/results_smollm3_checkpoints"),
    ("K2-Horizon-7B", "results/results_k2_horizon_checkpoints"),
)
EVALUATION_KEYS = {
    "attempts",
    "discovered_attempt",
    "result",
    "model_answer",
}


class TargetedCohortError(RuntimeError):
    """An input or source-consistency error in targeted cohort discovery."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stable_hash(*parts: Any, length: int = 24) -> str:
    identity = "\0".join(str(part) for part in parts)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:length]


def _stable_seed(seed: int, cohort: str) -> int:
    digest = hashlib.sha256(
        f"targeted-cohort-sample\0{seed}\0{cohort}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _relative_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError as error:
        raise TargetedCohortError(
            f"source path is outside the repository root: {path}"
        ) from error


def _register_source(
    path: Path,
    repo_root: Path,
    sources: dict[str, dict[str, Any]],
    role: str,
    **context: Any,
) -> str:
    """Hash one source and accumulate its roles and model/checkpoint context."""
    relative = _relative_path(path, repo_root)
    try:
        data = path.read_bytes()
    except OSError as error:
        raise TargetedCohortError(f"cannot read source {path}: {error}") from error
    digest = _sha256(data)
    _register_digest(relative, digest, sources, role, **context)
    return digest


def _register_digest(
    relative: str,
    digest: str,
    sources: dict[str, dict[str, Any]],
    role: str,
    **context: Any,
) -> None:
    """Register a previously computed digest without rereading a large file."""
    record = sources.get(relative)
    if record is None:
        record = {"path": relative, "sha256": digest, "roles": [], "contexts": []}
        sources[relative] = record
    elif record["sha256"] != digest:
        raise TargetedCohortError(f"source changed during cohort discovery: {path}")
    if role not in record["roles"]:
        record["roles"].append(role)
    normalized_context = {key: value for key, value in context.items() if value is not None}
    if normalized_context and normalized_context not in record["contexts"]:
        record["contexts"].append(normalized_context)


def _read_json(
    path: Path,
    repo_root: Path,
    sources: dict[str, dict[str, Any]],
    role: str,
    **context: Any,
) -> tuple[dict[str, Any], str, str]:
    relative = _relative_path(path, repo_root)
    try:
        data = path.read_bytes()
        payload = json.loads(data)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise TargetedCohortError(f"cannot read JSON source {path}: {error}") from error
    if not isinstance(payload, dict):
        raise TargetedCohortError(f"source JSON is not an object: {path}")
    digest = _sha256(data)
    _register_digest(relative, digest, sources, role, **context)
    return payload, relative, digest


def _resolve_source(repo_root: Path, source: Any, description: str) -> Path:
    if not isinstance(source, str) or not source:
        raise TargetedCohortError(f"{description} must be a non-empty source path")
    candidate = Path(source)
    path = candidate if candidate.is_absolute() else repo_root / candidate
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise TargetedCohortError(f"missing {description} {path}: {error}") from error
    _relative_path(resolved, repo_root)
    if not resolved.is_file():
        raise TargetedCohortError(f"{description} is not a file: {resolved}")
    return resolved


def _source_path_allow_missing(repo_root: Path, source: Any, description: str) -> Path:
    """Resolve a manifest path while allowing absence for answer-source reporting."""
    if not isinstance(source, str) or not source:
        raise TargetedCohortError(f"{description} must be a non-empty source path")
    candidate = Path(source)
    path = candidate if candidate.is_absolute() else repo_root / candidate
    resolved = path.resolve()
    _relative_path(resolved, repo_root)
    return resolved


def _validate_payload(payload: Mapping[str, Any], path: Path) -> tuple[list[dict[str, Any]], int]:
    if payload.get("complete") is not True:
        raise TargetedCohortError(f"source artifact is incomplete: {path}")
    if payload.get("rollout_offset", 0) not in (None, 0):
        raise TargetedCohortError(f"source artifact is not a zero-offset merge: {path}")
    rollouts = payload.get("num_rollouts")
    if isinstance(rollouts, bool) or not isinstance(rollouts, int) or rollouts < PREFIX_ROLLOUTS:
        raise TargetedCohortError(
            f"source artifact has fewer than {PREFIX_ROLLOUTS} rollouts: {path}"
        )
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise TargetedCohortError(f"source artifact has no samples: {path}")
    if any(not isinstance(sample, dict) for sample in samples):
        raise TargetedCohortError(f"source artifact has a non-object sample: {path}")
    return samples, rollouts


def _fact_key(sample: Mapping[str, Any]) -> str:
    """Use the same evaluation-field-free identity as the endpoint analysis."""
    core = {key: value for key, value in sample.items() if key not in EVALUATION_KEYS}
    return json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _question_answer(sample: Mapping[str, Any], path: Path, index: int) -> tuple[str, str]:
    question = sample.get("question")
    answer = sample.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise TargetedCohortError(f"sample {index} has no question in {path}")
    if not isinstance(answer, str) or not answer.strip():
        raise TargetedCohortError(f"sample {index} has no reference answer in {path}")
    return question, answer


def _first_prefix(
    sample: Mapping[str, Any], path: Path, sample_index: int
) -> list[dict[str, Any]]:
    attempts = sample.get("attempts")
    if not isinstance(attempts, list) or len(attempts) < PREFIX_ROLLOUTS:
        count = len(attempts) if isinstance(attempts, list) else 0
        raise TargetedCohortError(
            f"sample {sample_index} has {count} attempts; first {PREFIX_ROLLOUTS} required in {path}"
        )
    indexed: dict[int, dict[str, Any]] = {}
    for attempt in attempts:
        if not isinstance(attempt, dict):
            raise TargetedCohortError(
                f"sample {sample_index} has an invalid attempt in {path}"
            )
        answer_index = attempt.get("answer_index")
        if (
            isinstance(answer_index, bool)
            or not isinstance(answer_index, int)
            or answer_index < 0
        ):
            raise TargetedCohortError(
                f"sample {sample_index} has an invalid answer_index in {path}"
            )
        if answer_index in indexed:
            raise TargetedCohortError(
                f"sample {sample_index} has duplicate answer_index {answer_index} in {path}"
            )
        if attempt.get("question_index", 0) != 0:
            raise TargetedCohortError(
                f"sample {sample_index} has more than one question in {path}"
            )
        indexed[answer_index] = attempt
    missing = [index for index in range(PREFIX_ROLLOUTS) if index not in indexed]
    if missing:
        raise TargetedCohortError(
            f"sample {sample_index} has an incomplete first-{PREFIX_ROLLOUTS} prefix in {path}; "
            f"missing answer_index {missing[0]}"
        )
    prefix = [indexed[index] for index in range(PREFIX_ROLLOUTS)]
    for index, attempt in enumerate(prefix):
        result = attempt.get("result")
        if isinstance(result, bool) or result not in (0, 1):
            raise TargetedCohortError(
                f"sample {sample_index}, answer_index {index} has invalid result in {path}"
            )
    return prefix


def _sample_metadata_id(sample: Mapping[str, Any]) -> Any:
    if sample.get("_manifest_original_index") is not None:
        return sample.get("_manifest_original_index")
    return sample.get("index")


def _make_fact_id(
    model: str, dataset: str, sample_index: int, question: str, gt: str
) -> str:
    return _stable_hash("fact", model, dataset, sample_index, question, gt)


def _make_occurrence(
    *,
    source_path: str,
    source_sha256: str,
    count_source_path: str,
    count_source_sha256: str,
    model: str,
    dataset: str,
    question: str,
    gt: str,
    sample_index: int,
    source_sample_id: Any,
    attempt: Mapping[str, Any],
    cohort: str,
    checkpoint: str | None = None,
    checkpoint_order_index: int | None = None,
    event_id: str | None = None,
    interval_start_checkpoint: str | None = None,
    interval_end_checkpoint: str | None = None,
    previous_success_checkpoint: str | None = None,
    next_success_checkpoint: str | None = None,
    **selection: Any,
) -> dict[str, Any]:
    answer_index = attempt.get("answer_index")
    answer = attempt.get("model_answer")
    if isinstance(answer_index, bool) or not isinstance(answer_index, int):
        raise TargetedCohortError("attempt is missing its stable answer_index")
    if not isinstance(answer, str) or not answer.strip():
        raise TargetedCohortError("cannot create an occurrence without answer text")
    record: dict[str, Any] = {
        "id": _stable_hash("occurrence", source_path, sample_index, answer_index),
        "fact_id": _make_fact_id(model, dataset, sample_index, question, gt),
        "source_path": source_path,
        "source_sha256": source_sha256,
        "count_source_path": count_source_path,
        "count_source_sha256": count_source_sha256,
        "model": model,
        "dataset": dataset,
        "question": question,
        "answer": answer,
        "gt": gt,
        "sample_index": sample_index,
        "source_sample_id": source_sample_id,
        "attempt_index": answer_index,
        "source_attempt_position": answer_index,
        "greedy_label": attempt.get("greedy_label"),
        "checkpoint": checkpoint,
        "checkpoint_order_index": checkpoint_order_index,
        "event_id": event_id,
        "interval_start_checkpoint": interval_start_checkpoint,
        "interval_end_checkpoint": interval_end_checkpoint,
        "previous_success_checkpoint": previous_success_checkpoint,
        "next_success_checkpoint": next_success_checkpoint,
        "cohort_memberships": [cohort],
    }
    record.update(selection)
    return record


def certified_loss_bits(
    base_correct: int,
    final_correct: int,
    trials: int = PREFIX_ROLLOUTS,
    alpha: float = ENDPOINT_ALPHA,
) -> float | None:
    """Return the paper's certified endpoint loss at one rollout budget.

    This mirrors ``analysis.certified_removal_table.summarize_top_facts``:
    facts with at least one base success are compared using the one-sided
    Clopper--Pearson lower bound for base and upper bound for final, each with
    tail error probability 0.025.  A missing base success cannot certify loss.
    """
    if (
        isinstance(trials, bool)
        or not isinstance(trials, int)
        or trials < 1
        or isinstance(base_correct, bool)
        or not isinstance(base_correct, int)
        or isinstance(final_correct, bool)
        or not isinstance(final_correct, int)
        or not 0 <= base_correct <= trials
        or not 0 <= final_correct <= trials
        or not 0.0 < alpha < 1.0
    ):
        raise ValueError("invalid certified-loss inputs")
    if base_correct == 0:
        return None
    from analysis.knowledge_recovery_scaling import (
        clopper_pearson_lower_bound,
        clopper_pearson_upper_bound,
    )

    base_lower = float(clopper_pearson_lower_bound(base_correct, trials, alpha=alpha))
    final_upper = float(clopper_pearson_upper_bound(final_correct, trials, alpha=alpha))
    return math.log2(base_lower / final_upper)


def validate_answer_prefix_identity(
    count_prefixes: Sequence[Sequence[Mapping[str, Any]]],
    answer_prefixes: Sequence[Sequence[Mapping[str, Any]]],
    count_payload: Mapping[str, Any],
    answer_payload: Mapping[str, Any],
    *,
    count_source: str,
    answer_source: str,
) -> None:
    """Fail unless answer text maps to the same ordered first-128 outcomes.

    The source manifest is authoritative for path pairing.  This additional
    check prevents an answer-bearing file with merely equal aggregate counts
    from being substituted for the compact count source.
    """
    if count_payload.get("generation_policy") != answer_payload.get("generation_policy"):
        raise TargetedCohortError(
            f"answer-text and count-source generation policies differ: {answer_source} / {count_source}"
        )
    if count_payload.get("few_shots") != answer_payload.get("few_shots"):
        raise TargetedCohortError(
            f"answer-text and count-source few-shot settings differ: {answer_source} / {count_source}"
        )
    if len(count_prefixes) != len(answer_prefixes):
        raise TargetedCohortError(
            f"answer-text and count-source fact counts differ: {answer_source} / {count_source}"
        )
    for fact_index, (count_prefix, answer_prefix) in enumerate(
        zip(count_prefixes, answer_prefixes)
    ):
        count_results = [attempt.get("result") for attempt in count_prefix]
        answer_results = [attempt.get("result") for attempt in answer_prefix]
        if count_results != answer_results:
            raise TargetedCohortError(
                f"answer-text source rollout results differ at fact {fact_index}; "
                f"{answer_source} is not the same first-128 occurrence prefix as {count_source}"
            )


def validate_rerun_answer_source(
    count_prefixes: Sequence[Sequence[Mapping[str, Any]]],
    answer_prefixes: Sequence[Sequence[Mapping[str, Any]]],
    count_payload: Mapping[str, Any],
    answer_payload: Mapping[str, Any],
    *,
    count_source: str,
    answer_source: str,
) -> dict[str, Any]:
    """Check that an independent re-run used the same settings and facts.

    Unlike :func:`validate_answer_prefix_identity`, per-rollout outcomes may
    differ (e.g. nondeterministic MoE batching). Divergence is returned for
    reporting rather than rejected.
    """
    count_policy = count_payload.get("generation_policy")
    answer_policy = answer_payload.get("generation_policy")
    policy_extras: dict[str, Any] = {}
    if isinstance(count_policy, Mapping) and isinstance(answer_policy, Mapping):
        policy_extras = {
            key: answer_policy[key]
            for key in RERUN_ALLOWED_POLICY_EXTRAS
            if key in answer_policy and key not in count_policy
        }
        answer_policy = {k: v for k, v in answer_policy.items() if k not in policy_extras}
    for key in RERUN_MATCHED_SETTINGS:
        expected = count_payload.get(key)
        actual = answer_policy if key == "generation_policy" else answer_payload.get(key)
        if expected != actual:
            raise TargetedCohortError(
                f"re-run answer source {key} differs from count source: "
                f"{answer_source} / {count_source}"
            )
    if len(count_prefixes) != len(answer_prefixes):
        raise TargetedCohortError(
            f"re-run answer source fact count differs: {answer_source} / {count_source}"
        )
    differing_rollouts = 0
    differing_facts = 0
    count_total = 0
    answer_total = 0
    for count_prefix, answer_prefix in zip(count_prefixes, answer_prefixes):
        count_results = [int(attempt["result"]) for attempt in count_prefix]
        answer_results = [int(attempt["result"]) for attempt in answer_prefix]
        differing_rollouts += sum(a != b for a, b in zip(count_results, answer_results))
        differing_facts += sum(count_results) != sum(answer_results)
        count_total += sum(count_results)
        answer_total += sum(answer_results)
    return {
        "facts": len(count_prefixes),
        "rollouts": len(count_prefixes) * PREFIX_ROLLOUTS,
        "differing_rollout_results": differing_rollouts,
        "facts_with_different_first128_counts": differing_facts,
        "count_source_correct": count_total,
        "rerun_correct": answer_total,
        "rerun_policy_extras": policy_extras,
    }


def bracketed_zero_runs(success_counts: Sequence[int]) -> list[tuple[int, int]]:
    """Return maximal zero-count runs with a successful checkpoint on each side."""
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in success_counts):
        raise ValueError("success_counts must contain non-negative integers")
    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(success_counts):
        if success_counts[index] != 0:
            index += 1
            continue
        start = index
        while index < len(success_counts) and success_counts[index] == 0:
            index += 1
        end = index - 1
        if start > 0 and end + 1 < len(success_counts):
            if success_counts[start - 1] > 0 and success_counts[end + 1] > 0:
                runs.append((start, end))
    return runs


def sample_targeted_cohorts(
    built: Mapping[str, Any],
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Independently sample each pool and deduplicate only for judge requests."""
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
        raise TargetedCohortError("sample_size must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TargetedCohortError("seed must be an integer")
    pools = built.get("pools")
    if not isinstance(pools, Mapping):
        raise TargetedCohortError("built cohorts must contain a pools mapping")
    samples: dict[str, list[dict[str, Any]]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    memberships: dict[str, set[str]] = defaultdict(set)
    cohort_names = tuple(built.get("cohorts", COHORTS))
    for cohort in cohort_names:
        pool = pools.get(cohort)
        if not isinstance(pool, Sequence) or isinstance(pool, (str, bytes)):
            raise TargetedCohortError(f"pool {cohort!r} is missing or invalid")
        ids = [row.get("id") for row in pool if isinstance(row, Mapping)]
        if len(ids) != len(pool) or len(ids) != len(set(ids)):
            raise TargetedCohortError(f"pool {cohort!r} has invalid or duplicate occurrence IDs")
        cohort_seed = _stable_seed(seed, cohort)
        count = min(sample_size, len(pool))
        selected = random.Random(cohort_seed).sample(list(pool), count)
        samples[cohort] = [dict(row) for row in selected]
        metadata[cohort] = {
            "pool_size": len(pool),
            "sample_size": count,
            "requested_sample_size": sample_size,
            "seed": cohort_seed,
            "root_seed": seed,
            "seed_derivation": "sha256('targeted-cohort-sample\\0{root_seed}\\0{cohort}') first 8 bytes",
        }
        for row in selected:
            memberships[str(row["id"])].add(cohort)

    unique_occurrences: list[dict[str, Any]] = []
    unique_by_id: dict[str, dict[str, Any]] = {}
    for cohort in cohort_names:
        for row in samples[cohort]:
            row["cohort_memberships"] = [name for name in cohort_names if name in memberships[row["id"]]]
            occurrence = unique_by_id.get(row["id"])
            if occurrence is None:
                occurrence = dict(row)
                unique_by_id[row["id"]] = occurrence
                unique_occurrences.append(occurrence)
            else:
                occurrence["cohort_memberships"] = [
                    name for name in cohort_names if name in memberships[row["id"]]
                ]
                if (
                    occurrence.get("source_path") != row.get("source_path")
                    or occurrence.get("sample_index") != row.get("sample_index")
                    or occurrence.get("attempt_index") != row.get("attempt_index")
                ):
                    raise TargetedCohortError(
                        f"occurrence ID collision has inconsistent provenance: {row['id']}"
                    )
    return {
        "samples": samples,
        "metadata": metadata,
        "unique_occurrences": unique_occurrences,
    }


def _empty_pools() -> dict[str, list[dict[str, Any]]]:
    return {cohort: [] for cohort in COHORTS}


def _endpoint_group_index(groups: Any) -> dict[tuple[str, str], dict[str, Any]]:
    if not isinstance(groups, list):
        raise TargetedCohortError("endpoint source manifest has no groups list")
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for group in groups:
        if not isinstance(group, dict):
            raise TargetedCohortError("endpoint source manifest has an invalid group")
        model_key = group.get("model_key")
        dataset_key = group.get("dataset_key")
        key = (model_key, dataset_key)
        if not all(isinstance(part, str) for part in key):
            raise TargetedCohortError("endpoint source group has invalid model/dataset keys")
        if key in indexed:
            raise TargetedCohortError(f"duplicate endpoint source group {key}")
        expected_model = next(
            (label for label, candidate_key in MODEL_KEYS.items() if candidate_key == model_key),
            None,
        )
        expected_dataset = next(
            (label for label, candidate_key in DATASET_KEYS.items() if candidate_key == dataset_key),
            None,
        )
        if group.get("model") != expected_model or group.get("dataset") != expected_dataset:
            raise TargetedCohortError(
                f"endpoint source labels do not match manifest keys for {key}: "
                f"{group.get('model')!r}/{group.get('dataset')!r}"
            )
        indexed[key] = group
    expected = {(key, dataset) for key in MODEL_KEYS.values() for dataset in DATASET_KEYS.values()}
    missing = sorted(expected - set(indexed))
    if missing:
        raise TargetedCohortError(
            f"endpoint source manifest is missing model/dataset groups: {missing}"
        )
    return indexed


def _count_prefixes(
    samples: Sequence[Mapping[str, Any]], path: Path
) -> tuple[list[int], list[list[dict[str, Any]]]]:
    counts: list[int] = []
    prefixes: list[list[dict[str, Any]]] = []
    for index, sample in enumerate(samples):
        prefix = _first_prefix(sample, path, index)
        prefixes.append(prefix)
        counts.append(sum(int(attempt["result"]) for attempt in prefix))
    return counts, prefixes


def _excluded(
    exclusions: list[dict[str, Any]],
    cohort: str,
    reason: str,
    **details: Any,
) -> None:
    record = {"cohort": cohort, "reason": reason}
    record.update({key: value for key, value in details.items() if value is not None})
    exclusions.append(record)


def _available_answer(attempt: Mapping[str, Any]) -> tuple[bool, str]:
    answer = attempt.get("model_answer")
    label = attempt.get("greedy_label")
    if not isinstance(answer, str) or not answer.strip():
        return False, "missing_model_answer"
    if label not in ELIGIBLE_GREEDY_LABELS:
        if label == "invalid" or label is None:
            return False, "ineligible_or_missing_greedy_label"
        return False, "not_an_exact_match_rejection_label"
    return True, ""


def _collect_endpoint_group(
    group: Mapping[str, Any],
    model_key: str,
    dataset_key: str,
    repo_root: Path,
    sources: dict[str, dict[str, Any]],
    pools: dict[str, list[dict[str, Any]]],
    exclusions: list[dict[str, Any]],
    coverage_by_group: dict[str, dict[str, Any]],
    rerun_answer_path: Path | None = None,
) -> None:
    """Collect endpoint cohorts for one model/dataset group.

    With ``rerun_answer_path``, facts are still selected from the manifest's
    count sources, but answer text comes from an independent re-run of the
    same endpoint. Its settings, facts, and references must match; its
    per-rollout outcomes are not required to match and their divergence is
    recorded in coverage.
    """
    model = group.get("model")
    dataset = group.get("dataset")
    source_paths = group.get("source_paths")
    fit_paths = group.get("fit_source_paths")
    if not isinstance(model, str) or not isinstance(dataset, str):
        raise TargetedCohortError(f"endpoint group {model_key}/{dataset_key} has invalid labels")
    if not isinstance(source_paths, list) or len(source_paths) != 2:
        raise TargetedCohortError(f"endpoint group {model}/{dataset} must name two source_paths")
    if not isinstance(fit_paths, list) or len(fit_paths) != 2:
        raise TargetedCohortError(f"endpoint group {model}/{dataset} must name two fit_source_paths")
    base_path = _resolve_source(repo_root, source_paths[0], "endpoint base count source")
    final_path = _resolve_source(repo_root, source_paths[1], "endpoint final count source")
    if rerun_answer_path is None:
        fit_final_path = _source_path_allow_missing(
            repo_root, fit_paths[1], "endpoint final answer source"
        )
    else:
        fit_final_path = _resolve_source(
            repo_root,
            _relative_path(rerun_answer_path, repo_root),
            "endpoint re-run answer source",
        )
    base_payload, base_rel, base_hash = _read_json(
        base_path, repo_root, sources, "endpoint_count_source", model=model, dataset=dataset, endpoint="base"
    )
    final_payload, final_rel, final_hash = _read_json(
        final_path, repo_root, sources, "endpoint_count_source", model=model, dataset=dataset, endpoint="final"
    )
    base_samples, _ = _validate_payload(base_payload, base_path)
    final_samples, _ = _validate_payload(final_payload, final_path)
    if len(base_samples) != len(final_samples):
        raise TargetedCohortError(f"base/final fact counts differ for {model}/{dataset}")
    base_keys = [_fact_key(sample) for sample in base_samples]
    final_keys = [_fact_key(sample) for sample in final_samples]
    if base_keys != final_keys:
        raise TargetedCohortError(f"endpoint base/final facts are misaligned for {model}/{dataset}")
    base_counts, base_prefixes = _count_prefixes(base_samples, base_path)
    final_counts, final_prefixes = _count_prefixes(final_samples, final_path)
    fit_rel = _relative_path(fit_final_path, repo_root)
    fit_payload = final_payload
    fit_samples = final_samples
    fit_prefixes = final_prefixes
    fit_hash = final_hash
    fit_source_valid = fit_final_path == final_path
    answer_source_failure_reason: str | None = None
    if not fit_source_valid:
        if not fit_final_path.is_file():
            answer_source_failure_reason = "missing_answer_text_source"
        else:
            try:
                fit_payload, fit_rel, fit_hash = _read_json(
                    fit_final_path,
                    repo_root,
                    sources,
                    "endpoint_rerun_answer_text_source"
                    if rerun_answer_path is not None
                    else "endpoint_answer_text_source",
                    model=model,
                    dataset=dataset,
                    endpoint="final",
                )
                fit_samples, _ = _validate_payload(fit_payload, fit_final_path)
                _fit_counts, fit_prefixes = _count_prefixes(fit_samples, fit_final_path)
            except TargetedCohortError:
                if rerun_answer_path is not None:
                    raise
                answer_source_failure_reason = "incomplete_or_unreadable_answer_text_source"
                fit_payload = final_payload
                fit_samples = final_samples
                fit_prefixes = final_prefixes
                fit_hash = final_hash
            else:
                fit_source_valid = True
    if fit_source_valid and fit_final_path != final_path:
        fit_keys = [_fact_key(sample) for sample in fit_samples]
        if fit_keys != final_keys:
            raise TargetedCohortError(
                f"answer-text source fact identity/order mismatch for {model}/{dataset}: "
                f"{fit_final_path} is not aligned to {final_path}"
            )
        fit_counts = [sum(int(attempt["result"]) for attempt in prefix) for prefix in fit_prefixes]
        if rerun_answer_path is not None:
            rerun_divergence = validate_rerun_answer_source(
                final_prefixes,
                fit_prefixes,
                final_payload,
                fit_payload,
                count_source=final_rel,
                answer_source=fit_rel,
            )
        else:
            if final_counts != fit_counts:
                raise TargetedCohortError(
                    f"answer-text source first-128 correctness differs from manifest count source "
                    f"for {model}/{dataset}: {fit_final_path} / {final_path}"
                )
            validate_answer_prefix_identity(
                final_prefixes,
                fit_prefixes,
                final_payload,
                fit_payload,
                count_source=final_rel,
                answer_source=fit_rel,
            )
        for index, (final_sample, fit_sample) in enumerate(zip(final_samples, fit_samples)):
            if _question_answer(final_sample, final_path, index) != _question_answer(fit_sample, fit_final_path, index):
                raise TargetedCohortError(
                    f"answer-text source question/reference mismatch at fact {index} for {model}/{dataset}"
                )

    if rerun_answer_path is not None:
        answer_counts = [
            sum(int(attempt["result"]) for attempt in prefix) for prefix in fit_prefixes
        ]
        answer_source_fields: dict[str, Any] = {"answer_source": "independent_rerun"}
    else:
        rerun_divergence = None
        answer_counts = final_counts
        answer_source_fields = {}

    expected_certified_facts = 0
    requested_forgotten_rejections = 0
    available_forgotten = 0
    certified_index_bits: dict[int, float] = {}
    for index, (base_correct, final_correct) in enumerate(zip(base_counts, final_counts)):
        bits = certified_loss_bits(base_correct, final_correct)
        if bits is not None and bits >= LOSS_THRESHOLD_BITS:
            expected_certified_facts += 1
            certified_index_bits[index] = bits
            requested_forgotten_rejections += PREFIX_ROLLOUTS - answer_counts[index]

    has_answer_text = fit_source_valid and fit_payload.get("stores_model_answers") is not False and any(
        "model_answer" in attempt
        for sample in fit_samples
        for attempt in (sample.get("attempts") or [])[:PREFIX_ROLLOUTS]
        if isinstance(attempt, dict)
    )
    if not has_answer_text and answer_source_failure_reason is None:
        answer_source_failure_reason = "source_omits_model_answers"
    for index, bits in certified_index_bits.items():
        sample = fit_samples[index]
        question, gt = _question_answer(sample, fit_final_path, index)
        if not has_answer_text:
            continue
        for attempt in fit_prefixes[index]:
            if attempt["result"] != 0:
                continue
            valid, reason = _available_answer(attempt)
            if not valid:
                _excluded(
                    exclusions,
                    "forgotten_facts",
                    reason,
                    scope="occurrence",
                    model=model,
                    dataset=dataset,
                    source_path=fit_rel,
                    sample_index=index,
                    attempt_index=attempt["answer_index"],
                    certified_loss_bits=bits,
                )
                continue
            pools["forgotten_facts"].append(
                _make_occurrence(
                    source_path=fit_rel,
                    source_sha256=fit_hash,
                    count_source_path=final_rel,
                    count_source_sha256=final_hash,
                    model=model,
                    dataset=dataset,
                    question=question,
                    gt=gt,
                    sample_index=index,
                    source_sample_id=_sample_metadata_id(sample),
                    attempt=attempt,
                    cohort="forgotten_facts",
                    checkpoint="final",
                    certified_loss_bits=bits,
                    certified_base_correct=base_counts[index],
                    certified_final_correct=final_counts[index],
                    certified_trials=PREFIX_ROLLOUTS,
                    certified_endpoint_alpha=ENDPOINT_ALPHA,
                    **answer_source_fields,
                )
            )
            available_forgotten += 1

    if not has_answer_text:
        _excluded(
            exclusions,
            "forgotten_facts",
            answer_source_failure_reason or "source_omits_model_answers",
            scope="model_dataset",
            model=model,
            dataset=dataset,
            source_path=fit_rel,
            certified_fact_count=expected_certified_facts,
            requested_occurrences=requested_forgotten_rejections,
            excluded_occurrences=requested_forgotten_rejections,
        )
    coverage_by_group[f"{model_key}/{dataset_key}"] = {
        "model": model,
        "dataset": dataset,
        "certified_loss_fact_count": expected_certified_facts,
        "forgotten_facts_requested_rejected_occurrences": requested_forgotten_rejections,
        "forgotten_facts_answer_bearing_eligible_occurrences": available_forgotten,
        "forgotten_facts_unavailable_or_ineligible_occurrences": (
            requested_forgotten_rejections - available_forgotten
        ),
        "answer_text_available": has_answer_text,
        "count_source_paths": [base_rel, final_rel],
        "answer_text_source_path": fit_rel,
    }
    if rerun_divergence is not None:
        coverage_by_group[f"{model_key}/{dataset_key}"].update(
            {"answer_source": "independent_rerun", "rerun_divergence": rerun_divergence}
        )


def _trajectory_model_dataset(
    model: str, root: str, dataset_key: str
) -> tuple[str, str, Path]:
    trend_rel = Path(root) / dataset_key / "trend.json"
    return model, dataset_key, trend_rel


def _trajectory_checkpoint_info(
    trend: Mapping[str, Any], trend_path: Path, repo_root: Path
) -> list[dict[str, Any]]:
    checkpoints = trend.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise TargetedCohortError(f"trend manifest has no checkpoint list: {trend_path}")
    if trend.get("samples_per_question") != PREFIX_ROLLOUTS:
        raise TargetedCohortError(
            f"trajectory does not use {PREFIX_ROLLOUTS} rollouts per checkpoint: {trend_path}"
        )
    result = []
    for index, item in enumerate(checkpoints):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise TargetedCohortError(f"invalid checkpoint at index {index} in {trend_path}")
        path = _source_path_allow_missing(
            repo_root, item.get("file"), "trajectory checkpoint source"
        )
        result.append({"name": item["name"], "path": path, "order_index": index})
    return result


def _trajectory_pass_one(
    model: str,
    dataset: str,
    checkpoints: Sequence[Mapping[str, Any]],
    repo_root: Path,
    sources: dict[str, dict[str, Any]],
    exclusions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[int]], list[str]] | None:
    """Load and validate ordered exact-match counts, retaining no model text."""
    baseline_keys: list[str] | None = None
    facts: list[dict[str, Any]] | None = None
    all_counts: list[list[int]] = []
    source_paths: list[str] = []
    for checkpoint in checkpoints:
        path = Path(checkpoint["path"])
        if not path.is_file():
            _excluded(
                exclusions,
                "forget_and_reappear",
                "missing_checkpoint_source",
                scope="trajectory",
                model=model,
                dataset=dataset,
                checkpoint=checkpoint["name"],
                source_path=_relative_path(path, repo_root),
                requested_occurrences=None,
                excluded_occurrences=None,
            )
            return None
        try:
            payload, relative, _digest = _read_json(
                path,
                repo_root,
                sources,
                "trajectory_checkpoint_source",
                model=model,
                dataset=dataset,
                checkpoint=checkpoint["name"],
            )
            samples, _rollouts = _validate_payload(payload, path)
            keys = [_fact_key(sample) for sample in samples]
            counts, _prefixes = _count_prefixes(samples, path)
        except TargetedCohortError as error:
            _excluded(
                exclusions,
                "forget_and_reappear",
                "incomplete_or_unreadable_checkpoint_prefix",
                scope="trajectory",
                model=model,
                dataset=dataset,
                checkpoint=checkpoint["name"],
                source_path=_relative_path(path, repo_root),
                detail=str(error),
                requested_occurrences=None,
                excluded_occurrences=None,
            )
            return None
        if baseline_keys is None:
            baseline_keys = keys
            facts = []
            for index, sample in enumerate(samples):
                question, gt = _question_answer(sample, path, index)
                facts.append(
                    {
                        "fact_id": _make_fact_id(model, dataset, index, question, gt),
                        "sample_index": index,
                        "source_sample_id": _sample_metadata_id(sample),
                        "question": question,
                        "gt": gt,
                    }
                )
        elif keys != baseline_keys:
            _excluded(
                exclusions,
                "forget_and_reappear",
                "checkpoint_fact_identity_mismatch",
                scope="trajectory",
                model=model,
                dataset=dataset,
                checkpoint=checkpoint["name"],
                source_path=relative,
                requested_occurrences=None,
                excluded_occurrences=None,
            )
            return None
        all_counts.append(counts)
        source_paths.append(relative)
    if facts is None:
        return None
    fact_by_checkpoint = [list(row) for row in zip(*all_counts)]
    return facts, fact_by_checkpoint, source_paths


def _trajectory_pass_two(
    model: str,
    dataset: str,
    checkpoints: Sequence[Mapping[str, Any]],
    facts: Sequence[Mapping[str, Any]],
    qualifying_events: Mapping[int, Sequence[Mapping[str, Any]]],
    source_paths: Sequence[str],
    repo_root: Path,
    sources: dict[str, dict[str, Any]],
    pools: dict[str, list[dict[str, Any]]],
    exclusions: list[dict[str, Any]],
    coverage: dict[str, Any],
) -> None:
    requested = 0
    available = 0
    for checkpoint_index, checkpoint in enumerate(checkpoints):
        relevant = {
            fact_index: events
            for fact_index, events in qualifying_events.items()
            if any(event["start_index"] <= checkpoint_index <= event["end_index"] for event in events)
        }
        if not relevant:
            continue
        path = Path(checkpoint["path"])
        payload, relative, digest = _read_json(
            path,
            repo_root,
            sources,
            "trajectory_checkpoint_source",
            model=model,
            dataset=dataset,
            checkpoint=checkpoint["name"],
        )
        if relative != source_paths[checkpoint_index]:
            raise TargetedCohortError(f"trajectory source ordering changed at {path}")
        samples, _rollouts = _validate_payload(payload, path)
        for fact_index, events in relevant.items():
            sample = samples[fact_index]
            question, gt = _question_answer(sample, path, fact_index)
            if question != facts[fact_index]["question"] or gt != facts[fact_index]["gt"]:
                raise TargetedCohortError(
                    f"trajectory fact metadata changed between passes: {path} fact {fact_index}"
                )
            prefix = _first_prefix(sample, path, fact_index)
            event_memberships = [
                event
                for event in events
                if event["start_index"] <= checkpoint_index <= event["end_index"]
            ]
            requested += PREFIX_ROLLOUTS
            for attempt in prefix:
                valid, reason = _available_answer(attempt)
                if not valid:
                    _excluded(
                        exclusions,
                        "forget_and_reappear",
                        reason,
                        scope="occurrence",
                        model=model,
                        dataset=dataset,
                        source_path=relative,
                        sample_index=fact_index,
                        attempt_index=attempt["answer_index"],
                        checkpoint=checkpoint["name"],
                        event_ids=[event["event_id"] for event in event_memberships],
                    )
                    continue
                for event in event_memberships:
                    occurrence = _make_occurrence(
                        source_path=relative,
                        source_sha256=digest,
                        count_source_path=relative,
                        count_source_sha256=digest,
                        model=model,
                        dataset=dataset,
                        question=question,
                        gt=gt,
                        sample_index=fact_index,
                        source_sample_id=_sample_metadata_id(sample),
                        attempt=attempt,
                        cohort="forget_and_reappear",
                        checkpoint=checkpoint["name"],
                        checkpoint_order_index=checkpoint_index,
                        event_id=event["event_id"],
                        interval_start_checkpoint=event["start_checkpoint"],
                        interval_end_checkpoint=event["end_checkpoint"],
                        previous_success_checkpoint=event["previous_success_checkpoint"],
                        next_success_checkpoint=event["next_success_checkpoint"],
                    )
                    pools["forget_and_reappear"].append(occurrence)
                    available += 1
    coverage.update(
        {
            "requested_rejected_occurrences": requested,
            "answer_bearing_eligible_occurrences": available,
            "unavailable_or_ineligible_occurrences": requested - available,
            "complete": requested == available,
            "source_paths": list(source_paths),
        }
    )


def _collect_trajectory(
    model: str,
    dataset_key: str,
    trend_path: Path,
    repo_root: Path,
    sources: dict[str, dict[str, Any]],
    pools: dict[str, list[dict[str, Any]]],
    exclusions: list[dict[str, Any]],
    trajectory_coverage: dict[str, dict[str, Any]],
) -> None:
    dataset = dataset_key
    try:
        trend, trend_rel, _trend_hash = _read_json(
            trend_path,
            repo_root,
            sources,
            "trajectory_manifest",
            model=model,
            dataset=dataset,
        )
    except TargetedCohortError as error:
        _excluded(
            exclusions,
            "forget_and_reappear",
            "missing_or_invalid_trajectory_manifest",
            scope="trajectory",
            model=model,
            dataset=dataset,
            source_path=_relative_path(trend_path, repo_root),
            detail=str(error),
            requested_occurrences=None,
            excluded_occurrences=None,
        )
        trajectory_coverage[f"{model}/{dataset}"] = {
            "model": model,
            "dataset": dataset,
            "complete": False,
            "reason": "missing_or_invalid_trajectory_manifest",
            "source_path": _relative_path(trend_path, repo_root),
        }
        return
    checkpoints = _trajectory_checkpoint_info(trend, trend_path, repo_root)
    loaded = _trajectory_pass_one(
        model, dataset, checkpoints, repo_root, sources, exclusions
    )
    if loaded is None:
        trajectory_coverage[f"{model}/{dataset}"] = {
            "model": model,
            "dataset": dataset,
            "complete": False,
            "reason": "checkpoint_source_missing_or_misaligned",
            "trajectory_manifest_path": trend_rel,
        }
        return
    facts, counts_by_fact, source_paths = loaded
    qualifying_events: dict[int, list[dict[str, Any]]] = {}
    event_count = 0
    requested = 0
    for fact_index, counts in enumerate(counts_by_fact):
        for start_index, end_index in bracketed_zero_runs(counts):
            event_id = _stable_hash(
                "forgetting-event",
                model,
                dataset,
                facts[fact_index]["fact_id"],
                checkpoints[start_index]["name"],
                checkpoints[end_index]["name"],
            )
            event = {
                "event_id": event_id,
                "start_index": start_index,
                "end_index": end_index,
                "start_checkpoint": checkpoints[start_index]["name"],
                "end_checkpoint": checkpoints[end_index]["name"],
                "previous_success_checkpoint": checkpoints[start_index - 1]["name"],
                "next_success_checkpoint": checkpoints[end_index + 1]["name"],
            }
            qualifying_events.setdefault(fact_index, []).append(event)
            event_count += 1
            requested += (end_index - start_index + 1) * PREFIX_ROLLOUTS
    group_coverage: dict[str, Any] = {
        "model": model,
        "dataset": dataset,
        "complete": True,
        "trajectory_manifest_path": trend_rel,
        "checkpoint_count": len(checkpoints),
        "fact_count": len(facts),
        "qualifying_event_count": event_count,
        "qualifying_zero_checkpoint_count": requested // PREFIX_ROLLOUTS,
        "requested_rejected_occurrences": requested,
        "answer_bearing_eligible_occurrences": 0,
        "unavailable_or_ineligible_occurrences": requested,
        "source_paths": source_paths,
    }
    _trajectory_pass_two(
        model,
        dataset,
        checkpoints,
        facts,
        qualifying_events,
        source_paths,
        repo_root,
        sources,
        pools,
        exclusions,
        group_coverage,
    )
    trajectory_coverage[f"{model}/{dataset}"] = group_coverage


def build_targeted_cohorts(
    repo_root: Path = REPO_ROOT,
    *,
    qwen_rerun: bool = False,
    qwen_answer_root: Path = QWEN_RERUN_ANSWER_ROOT,
    manifest_path: Path = ENDPOINT_MANIFEST,
) -> dict[str, Any]:
    """Discover all targeted populations from the repository's source records.

    With ``qwen_rerun``, only the Qwen endpoint groups are collected, using
    the independent re-run answer files under ``QWEN_RERUN_ANSWER_ROOT`` as
    answer text for the forgotten-fact cohort.

    Missing or incomplete answer occurrences are recorded in ``exclusions``
    and quantified in ``coverage``.
    """
    root = repo_root.resolve()
    pools = _empty_pools()
    source_records: dict[str, dict[str, Any]] = {}
    exclusions: list[dict[str, Any]] = []
    endpoint_coverage: dict[str, dict[str, Any]] = {}
    trajectory_coverage: dict[str, dict[str, Any]] = {}

    manifest_path = _resolve_source(root, manifest_path.as_posix(), "endpoint source manifest")
    manifest, manifest_rel, _manifest_hash = _read_json(
        manifest_path, root, source_records, "endpoint_source_manifest"
    )
    group_index = _endpoint_group_index(manifest.get("groups"))
    model_keys = (QWEN_RERUN_MODEL_KEY,) if qwen_rerun else tuple(MODEL_KEYS.values())
    for model_key in model_keys:
        for dataset_key in DATASET_KEYS.values():
            group = group_index[(model_key, dataset_key)]
            rerun_path = (
                root / qwen_answer_root / dataset_key / QWEN_RERUN_FILENAME
                if qwen_rerun
                else None
            )
            _collect_endpoint_group(
                group,
                model_key,
                dataset_key,
                root,
                source_records,
                pools,
                exclusions,
                endpoint_coverage,
                rerun_answer_path=rerun_path,
            )
    for model, trajectory_root in (() if qwen_rerun else TRAJECTORY_ROOTS):
        for dataset_key in DATASET_KEYS.values():
            _model, _dataset, trend_path = _trajectory_model_dataset(
                model, trajectory_root, dataset_key
            )
            _collect_trajectory(
                model,
                dataset_key,
                root / trend_path,
                root,
                source_records,
                pools,
                exclusions,
                trajectory_coverage,
            )

    coverage = {
        "forgotten_facts": {
            "requested_rejected_occurrences": sum(
                group["forgotten_facts_requested_rejected_occurrences"]
                for group in endpoint_coverage.values()
            ),
            "answer_bearing_eligible_occurrences": len(pools["forgotten_facts"]),
            "unavailable_or_ineligible_occurrences": sum(
                group["forgotten_facts_unavailable_or_ineligible_occurrences"]
                for group in endpoint_coverage.values()
            ),
            "by_model_dataset": endpoint_coverage,
        },
        "forget_and_reappear": {
            "requested_rejected_occurrences": sum(
                group.get("requested_rejected_occurrences", 0)
                for group in trajectory_coverage.values()
            ),
            "answer_bearing_eligible_occurrences": len(pools["forget_and_reappear"]),
            "unavailable_or_ineligible_occurrences": sum(
                group.get("unavailable_or_ineligible_occurrences", 0)
                for group in trajectory_coverage.values()
            ),
            "by_model_dataset": trajectory_coverage,
        },
    }
    settings = {
        "endpoint_source_manifest": manifest_rel,
        "prefix_rollouts": PREFIX_ROLLOUTS,
        "certified_loss": {
            "calculation": "log2(Clopper-Pearson base lower / final upper)",
            "source_implementation": "analysis/certified_removal_table.py:summarize_top_facts",
            "endpoint_alpha": ENDPOINT_ALPHA,
            "loss_threshold_bits": LOSS_THRESHOLD_BITS,
            "screen": "facts with at least one base exact-match success in first 128",
            "cohort_rejection_labels": sorted(ELIGIBLE_GREEDY_LABELS),
        },
        "endpoint_answer_source": {
            "count_source_paths": "endpoint manifest source_paths, first 128 answer_index values",
            "answer_text_source_paths": "endpoint manifest fit_source_paths final entry",
            "prefix_consistency": "answer-text and count-source first-128 result vectors must match exactly",
        },
        "trajectory": {
            "roots": [root_path for _model, root_path in TRAJECTORY_ROOTS],
            "checkpoint_order_source": "each model/dataset trend.json checkpoints array",
            "qualifying_interval": "maximal consecutive zero-success checkpoints bracketed by positive-success checkpoints",
            "occurrences_per_checkpoint": PREFIX_ROLLOUTS,
        },
        "sample_size": DEFAULT_SAMPLE_SIZE,
        "seed": DEFAULT_SEED,
        "independent_sampling": True,
        "sampling": "uniform without replacement by occurrence ID within each cohort; undersized pools sampled in full",
        "deduplication": "only unique judge requests; cohort sample membership is retained",
    }
    cohort_names = QWEN_RERUN_COHORTS if qwen_rerun else COHORTS
    if qwen_rerun:
        pools = {cohort: pools[cohort] for cohort in cohort_names}
        coverage = {cohort: coverage[cohort] for cohort in cohort_names}
        settings["variant"] = "qwen_rerun"
        settings["models"] = ["Qwen3.5-35B-A3B"]
        settings["cohorts"] = list(cohort_names)
        settings["endpoint_answer_source"]["answer_text_source_paths"] = (
            f"{Path(qwen_answer_root).as_posix()}/<dataset>/{QWEN_RERUN_FILENAME}"
        )
        settings["endpoint_answer_source"]["prefix_consistency"] = (
            "facts and certified loss come from the manifest count sources; answer text "
            "comes from an independent re-run with matching generation policy, few-shot "
            "setting, thinking mode, facts, and references; per-rollout outcomes may differ "
            "and the eligible rejected answers are the re-run's first-128 rejections"
        )
    return {
        "cohorts": list(cohort_names),
        "pools": pools,
        "provenance": {
            "sources": sorted(
                source_records.values(), key=lambda item: item["path"]
            ),
        },
        "exclusions": exclusions,
        "coverage": coverage,
        "settings": settings,
    }


__all__ = [
    "COHORTS",
    "DEFAULT_SAMPLE_SIZE",
    "DEFAULT_SEED",
    "PREFIX_ROLLOUTS",
    "TargetedCohortError",
    "bracketed_zero_runs",
    "build_targeted_cohorts",
    "certified_loss_bits",
    "sample_targeted_cohorts",
    "validate_answer_prefix_identity",
    "validate_rerun_answer_source",
]
