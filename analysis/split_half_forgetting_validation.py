"""Compare binary and certified forgetting labels across independent splits.

This is a split-half stability analysis, not a ground-truth evaluation. All
1024 stored rollouts, including the documented greedy slot 0, are split into
disjoint estimation and held-out halves. Because this mixes greedy and sampled
rollouts, the usual iid coverage guarantee for Clopper-Pearson bounds does not
apply to the resulting decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.knowledge_recovery_scaling import (
    BOUNDARY_PAIRS,
    CERTIFIED_REMOVAL_ALPHA,
    DATASET_LABELS,
    _stable_seed,
    clopper_pearson_lower_bound,
    clopper_pearson_upper_bound,
    endpoint_path,
    load_prefix_counts,
)


ANALYSIS_NAME = "split_half_forgetting_validation"
ANALYSIS_VERSION = 2
SCHEMA_VERSION = 2
DEFAULT_DIRECTORY = Path("results/results_knowledge_recovery_scaling_1024")
DEFAULT_OUTPUT = Path(
    "results/split_half_forgetting_validation/split_half_forgetting_validation_v2.json"
)
# E uses up to half of the 1024 stored rollouts, leaving the other half for H.
DEFAULT_BUDGETS = tuple(2**power for power in range(10))
DEFAULT_REPETITIONS = 20
DEFAULT_BOOTSTRAP = 1000
DEFAULT_SEED = 20_260_923
DEFAULT_ROLLOUTS = 1024
GREEDY_INDEX = 0
ESTIMATION_SIZE = 512
HELDOUT_SIZE = 512
CERTIFIED_THRESHOLD_BITS = 1


def _positive_int(value: str) -> int:
    """Parse a positive integer for command-line options."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _validate_budgets(budgets: Iterable[int], estimation_rollouts: int) -> tuple[int, ...]:
    checked = tuple(budgets)
    if (
        not checked
        or any(isinstance(value, bool) or not isinstance(value, int) for value in checked)
        or tuple(sorted(set(checked))) != checked
        or checked[0] < 1
        or checked[-1] > estimation_rollouts
    ):
        raise ValueError(
            "budgets must be unique, increasing integers within the estimation pool"
        )
    return checked


def split_rollout_indices(
    rollouts: int,
    seed: int,
    pair_key: str,
    repetition: int,
    fact_key: str,
    endpoint: str,
    *,
    greedy_index: int | None = None,
    estimation_size: int = ESTIMATION_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic, disjoint E/H indices for one endpoint and fact.

    The endpoint label is included in the stable seed so base and post-training
    endpoints receive independent permutations. By default all stored indices,
    including greedy index 0, are eligible for either half.
    """
    if isinstance(rollouts, bool) or not isinstance(rollouts, int) or rollouts < 2:
        raise ValueError("rollouts must be an integer of at least two")
    if greedy_index is not None and (
        isinstance(greedy_index, bool)
        or not isinstance(greedy_index, int)
        or not 0 <= greedy_index < rollouts
    ):
        raise ValueError("greedy_index must identify a stored rollout")
    available_size = rollouts - (1 if greedy_index is not None else 0)
    if (
        isinstance(estimation_size, bool)
        or not isinstance(estimation_size, int)
        or estimation_size < 1
        or estimation_size >= available_size
    ):
        raise ValueError("estimation_size must be within 1..rollouts-1")
    if isinstance(repetition, bool) or not isinstance(repetition, int) or repetition < 1:
        raise ValueError("repetition must be a positive integer")

    available = np.arange(rollouts, dtype=np.int64)
    if greedy_index is not None:
        available = np.delete(available, greedy_index)
    rng = np.random.default_rng(
        _stable_seed(seed, pair_key, repetition, fact_key, endpoint)
    )
    shuffled = rng.permutation(available)
    estimation = shuffled[:estimation_size]
    heldout = shuffled[estimation_size:]
    estimation.flags.writeable = False
    heldout.flags.writeable = False
    return estimation, heldout


def _validate_outcome_matrix(outcomes: Any, name: str) -> np.ndarray:
    values = np.asarray(outcomes)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(f"{name} outcomes must be a non-empty fact-by-rollout matrix")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError(f"{name} outcomes must contain only zero and one")
    return values.astype(np.uint8, copy=False)


def _log2_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Compute log2 ratios with the expected zero-bound conventions."""
    result = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), -np.inf)
    numerator = np.broadcast_to(numerator, result.shape)
    denominator = np.broadcast_to(denominator, result.shape)
    positive_numerator = numerator > 0
    positive_denominator = denominator > 0
    both_positive = positive_numerator & positive_denominator
    result[both_positive] = np.log2(
        numerator[both_positive] / denominator[both_positive]
    )
    result[positive_numerator & ~positive_denominator] = np.inf
    return result


def estimate_decisions(
    base_estimation: Any,
    post_estimation: Any,
    budget: int,
    *,
    alpha: float = CERTIFIED_REMOVAL_ALPHA,
) -> dict[str, Any]:
    """Apply both forgetting labels to a prefix of each endpoint's outcomes."""
    base = _validate_outcome_matrix(base_estimation, "base estimation")
    post = _validate_outcome_matrix(post_estimation, "post estimation")
    if base.shape != post.shape:
        raise ValueError("base and post estimation outcomes must have the same shape")
    if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= base.shape[1]:
        raise ValueError("budget must be within the estimation rollout pool")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")

    base_counts = base[:, :budget].sum(axis=1, dtype=np.int64)
    post_counts = post[:, :budget].sum(axis=1, dtype=np.int64)
    base_lower = np.asarray(
        clopper_pearson_lower_bound(base_counts, budget, alpha=alpha), dtype=float
    )
    post_upper = np.asarray(
        clopper_pearson_upper_bound(post_counts, budget, alpha=alpha), dtype=float
    )
    delta = _log2_ratio(base_lower, post_upper)
    return {
        "base_counts": base_counts,
        "post_counts": post_counts,
        "base_lower": base_lower,
        "post_upper": post_upper,
        "delta": delta,
        "binary_positive": (base_counts >= 1) & (post_counts == 0),
        "certified_positive": delta >= CERTIFIED_THRESHOLD_BITS,
    }


def _ci95(values: np.ndarray) -> list[float] | None:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)]


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.full(np.broadcast_shapes(numerator.shape, denominator.shape), np.nan),
        where=denominator > 0,
    )


def _row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row["budget"],)


def _summarize_masks(
    *,
    budget: int,
    binary_e_positive: np.ndarray,
    binary_h_positive: np.ndarray,
    certified_e_positive: np.ndarray,
    certified_h_positive: np.ndarray,
    bootstrap_indices: np.ndarray,
) -> dict[str, Any]:
    """Summarize E/H XOR disagreements and retain fact-bootstrap draws."""
    labels = {
        "binary": (
            np.asarray(binary_e_positive, dtype=bool),
            np.asarray(binary_h_positive, dtype=bool),
        ),
        "certified": (
            np.asarray(certified_e_positive, dtype=bool),
            np.asarray(certified_h_positive, dtype=bool),
        ),
    }
    facts = labels["binary"][0].size
    if facts < 1 or any(
        array.size != facts for pair in labels.values() for array in pair
    ):
        raise ValueError("each E/H label vector must have one value per fact")

    def counts(mask: np.ndarray) -> np.ndarray:
        return np.asarray(mask[bootstrap_indices].sum(axis=1), dtype=float)

    raw: dict[str, Any] = {"budget": budget, "eligible_facts": int(facts), "_bootstrap": {}}
    denominator = np.full(bootstrap_indices.shape[0], facts, dtype=float)
    for metric, (e_positive, h_positive) in labels.items():
        e_negative = ~e_positive
        h_negative = ~h_positive
        masks = {
            f"{metric}_forgetting_count": e_positive,
            f"{metric}_not_forgetting_count": e_negative,
            f"{metric}_heldout_forgotten_count": h_positive,
            f"{metric}_heldout_not_forgotten_count": h_negative,
            f"{metric}_e_positive_h_positive_count": e_positive & h_positive,
            f"{metric}_e_positive_h_negative_count": e_positive & h_negative,
            f"{metric}_e_negative_h_positive_count": e_negative & h_positive,
            f"{metric}_e_negative_h_negative_count": e_negative & h_negative,
            f"{metric}_forgetting_xor_count": e_positive ^ h_positive,
        }
        for field, mask in masks.items():
            raw[field] = int(mask.sum())
            raw["_bootstrap"][field] = counts(mask)
        raw[f"{metric}_forgetting_rate"] = raw[
            f"{metric}_forgetting_count"
        ] / facts
        raw[f"{metric}_heldout_forgotten_rate"] = raw[
            f"{metric}_heldout_forgotten_count"
        ] / facts
        raw[f"{metric}_forgetting_xor_rate"] = raw[
            f"{metric}_forgetting_xor_count"
        ] / facts
        raw["_bootstrap"][f"{metric}_forgetting_rate"] = _divide(
            counts(e_positive), denominator
        )
        raw["_bootstrap"][f"{metric}_heldout_forgotten_rate"] = _divide(
            counts(h_positive), denominator
        )
        raw["_bootstrap"][f"{metric}_forgetting_xor_rate"] = _divide(
            counts(e_positive ^ h_positive), denominator
        )
    for field, draws in raw["_bootstrap"].items():
        raw[f"{field}_ci95"] = _ci95(draws)
    return raw


def _merge_bootstrap_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average repetitions and pool within-repetition fact bootstrap draws."""
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[_row_key(row)].append(row)
    merged = []
    point_fields = tuple(
        field for field in rows[0]
        if field not in {"_bootstrap", "budget"} and not field.endswith("_ci95")
    )
    ci_fields = tuple(field for field in rows[0]["_bootstrap"])
    for key, group in sorted(buckets.items()):
        row = {"budget": group[0]["budget"]}
        for field in point_fields:
            values = [item[field] for item in group if item[field] is not None]
            row[field] = float(np.mean(values)) if values else None
        for field in ci_fields:
            draws = [item["_bootstrap"].get(field) for item in group]
            usable = [np.asarray(item, dtype=float) for item in draws if item is not None]
            if not usable:
                row[f"{field}_ci95"] = None
                continue
            if any(item.shape != usable[0].shape for item in usable):
                raise ValueError(f"bootstrap draw shapes disagree for {field}")
            stacked = np.stack(usable, axis=0)
            finite = np.isfinite(stacked)
            draw_counts = finite.sum(axis=0)
            pooled_draws = np.divide(
                np.where(finite, stacked, 0.0).sum(axis=0),
                draw_counts,
                out=np.full(stacked.shape[1:], np.nan, dtype=float),
                where=draw_counts > 0,
            )
            row[f"{field}_ci95"] = _ci95(pooled_draws)
        merged.append(row)
    return merged


def _public_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if not key.startswith("_")}


def analyze_outcome_pair(
    base_outcomes: Any,
    post_outcomes: Any,
    fact_keys: Iterable[str],
    *,
    pair_key: str,
    repetition: int,
    seed: int,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    alpha: float = CERTIFIED_REMOVAL_ALPHA,
    estimation_size: int = ESTIMATION_SIZE,
    greedy_index: int | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[Any, ...], dict[str, np.ndarray]]]:
    """Analyze one pair of fact-aligned endpoint outcome matrices.

    Returns public repetition rows plus private fact masks used to construct
    pooled rows across model-dataset pairs.
    """
    base = _validate_outcome_matrix(base_outcomes, "base")
    post = _validate_outcome_matrix(post_outcomes, "post")
    if base.shape != post.shape:
        raise ValueError("base and post outcome matrices must have equal shape")
    keys = tuple(fact_keys)
    if len(keys) != base.shape[0]:
        raise ValueError("fact_keys must align with outcome rows")
    if len(set(keys)) != len(keys):
        raise ValueError("fact_keys must be unique within the pair")
    available_rollouts = base.shape[1] - (1 if greedy_index is not None else 0)
    if not 1 <= estimation_size < available_rollouts:
        raise ValueError("estimation_size must leave a held-out rollout")
    heldout_size = available_rollouts - estimation_size
    if heldout_size < 1:
        raise ValueError("at least one held-out rollout is required")
    checked_budgets = _validate_budgets(budgets, estimation_size)
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 1:
        raise ValueError("bootstrap must be a positive integer")

    pair_seed_key = pair_key
    indices_by_fact: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for fact_key in keys:
        base_e, base_h = split_rollout_indices(
            base.shape[1], seed, pair_seed_key, repetition, fact_key, "base",
            greedy_index=greedy_index, estimation_size=estimation_size,
        )
        post_e, post_h = split_rollout_indices(
            post.shape[1], seed, pair_seed_key, repetition, fact_key, "post",
            greedy_index=greedy_index, estimation_size=estimation_size,
        )
        indices_by_fact.append((base_e, base_h, post_e, post_h))
    base_e = np.stack([item[0] for item in indices_by_fact])
    base_h = np.stack([item[1] for item in indices_by_fact])
    post_e = np.stack([item[2] for item in indices_by_fact])
    post_h = np.stack([item[3] for item in indices_by_fact])
    base_e_values = np.take_along_axis(base, base_e, axis=1)
    base_h_values = np.take_along_axis(base, base_h, axis=1)
    post_e_values = np.take_along_axis(post, post_e, axis=1)
    post_h_values = np.take_along_axis(post, post_h, axis=1)
    rng = np.random.default_rng(_stable_seed(seed, pair_key, repetition, "fact-bootstrap"))
    bootstrap_indices = rng.integers(0, len(keys), size=(bootstrap, len(keys)))

    rows = []
    internals: dict[tuple[Any, ...], dict[str, np.ndarray]] = {}
    for budget in checked_budgets:
        decisions = estimate_decisions(
            base_e_values,
            post_e_values,
            budget,
            alpha=alpha,
        )
        heldout = estimate_decisions(
            base_h_values,
            post_h_values,
            heldout_size,
            alpha=alpha,
        )
        if np.any(np.isnan(decisions["delta"])) or np.any(np.isnan(heldout["delta"])):
            raise ValueError("unexpected NaN in a confidence-bound ratio")
        row = _summarize_masks(
            budget=budget,
            binary_e_positive=decisions["binary_positive"],
            binary_h_positive=heldout["binary_positive"],
            certified_e_positive=decisions["certified_positive"],
            certified_h_positive=heldout["certified_positive"],
            bootstrap_indices=bootstrap_indices,
        )
        rows.append(row)
        internals[_row_key(row)] = {
            "binary_e_positive": decisions["binary_positive"],
            "binary_h_positive": heldout["binary_positive"],
            "certified_e_positive": decisions["certified_positive"],
            "certified_h_positive": heldout["certified_positive"],
        }
    return rows, internals


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_indexed_outcomes(path: Path):
    loaded = load_prefix_counts(path, budgets=(), include_outcomes=True)
    if loaded.rollouts != DEFAULT_ROLLOUTS:
        raise ValueError(
            f"Expected {DEFAULT_ROLLOUTS} indexed rollouts in {path}; "
            f"found {loaded.rollouts}"
        )
    if loaded.rollout_outcomes is None:
        raise ValueError(f"Indexed loader did not return rollout outcomes for {path}")
    return loaded


def _outcomes_for_group(
    directory: Path,
    model_key: str,
    dataset_key: str,
    *,
    repetitions: int,
    budgets: tuple[int, ...],
    bootstrap: int,
    seed: int,
    alpha: float,
) -> tuple[dict[str, Any], dict[int, dict[tuple[Any, ...], dict[str, np.ndarray]]], list[dict[str, Any]]]:
    spec = BOUNDARY_PAIRS[model_key]
    paths = {
        endpoint: endpoint_path(spec, directory, dataset_key, label)
        for endpoint, label in (("base", "base"), ("post", "final"))
    }
    base_loaded = _load_indexed_outcomes(paths["base"])
    post_loaded = _load_indexed_outcomes(paths["post"])
    if base_loaded.fact_keys != post_loaded.fact_keys:
        raise ValueError(f"Endpoint facts are not aligned for {model_key}/{dataset_key}")
    if base_loaded.rollout_outcomes is None or post_loaded.rollout_outcomes is None:
        raise ValueError("indexed rollout outcomes are required")
    group_repetitions = []
    private_by_rep = {}
    summary_source_rows = []
    for repetition in range(1, repetitions + 1):
        rows, private = analyze_outcome_pair(
            base_loaded.rollout_outcomes,
            post_loaded.rollout_outcomes,
            base_loaded.fact_keys,
            pair_key=f"{model_key}/{dataset_key}",
            repetition=repetition,
            seed=seed,
            budgets=budgets,
            bootstrap=bootstrap,
            alpha=alpha,
        )
        group_repetitions.append({
            "repetition": repetition,
            "budget_rows": [_public_row(row) for row in rows],
        })
        summary_source_rows.extend(rows)
        private_by_rep[repetition] = private
    group = {
        "model_key": model_key,
        "model_label": spec["label"],
        "dataset_key": dataset_key,
        "dataset_label": DATASET_LABELS[dataset_key],
        "facts": len(base_loaded.fact_keys),
        "repetitions": group_repetitions,
        "summary": {
            "budget_rows": [
                _public_row(row)
                for row in _merge_bootstrap_rows(summary_source_rows)
            ]
        },
    }
    hashes = [
        {"path": str(path), "sha256": _hash_file(path)}
        for path in (paths["base"], paths["post"])
    ]
    return group, private_by_rep, hashes


def _pool_private_repetition(
    entries: list[dict[tuple[Any, ...], dict[str, np.ndarray]]],
    *,
    bootstrap: int,
    seed: int,
    repetition: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, np.ndarray]]] = defaultdict(list)
    for entry in entries:
        for key, data in entry.items():
            grouped[key].append(data)
    result = []
    for key, groups in sorted(grouped.items()):
        concatenated = {
            name: np.concatenate([group[name] for group in groups])
            for name in groups[0]
        }
        facts = concatenated["binary_e_positive"].size
        rng = np.random.default_rng(
            _stable_seed(seed, "pooled", repetition, key, "fact-bootstrap")
        )
        bootstrap_indices = rng.integers(0, facts, size=(bootstrap, facts))
        row = _summarize_masks(
            budget=key[0],
            binary_e_positive=concatenated["binary_e_positive"],
            binary_h_positive=concatenated["binary_h_positive"],
            certified_e_positive=concatenated["certified_e_positive"],
            certified_h_positive=concatenated["certified_h_positive"],
            bootstrap_indices=bootstrap_indices,
        )
        result.append(row)
    return result


def analyze(
    directory: Path = DEFAULT_DIRECTORY,
    *,
    pairs: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    budgets: Iterable[int] = DEFAULT_BUDGETS,
    repetitions: int = DEFAULT_REPETITIONS,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = CERTIFIED_REMOVAL_ALPHA,
) -> dict[str, Any]:
    """Analyze selected model-dataset pairs and return a versioned artifact."""
    selected_pairs = tuple(pairs) if pairs is not None else tuple(BOUNDARY_PAIRS)
    selected_datasets = tuple(datasets) if datasets is not None else tuple(DATASET_LABELS)
    if not selected_pairs or any(key not in BOUNDARY_PAIRS for key in selected_pairs):
        raise ValueError("pairs must contain known model keys")
    if len(set(selected_pairs)) != len(selected_pairs):
        raise ValueError("pairs must be unique")
    if not selected_datasets or any(key not in DATASET_LABELS for key in selected_datasets):
        raise ValueError("datasets must contain known dataset keys")
    if len(set(selected_datasets)) != len(selected_datasets):
        raise ValueError("datasets must be unique")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 1:
        raise ValueError("bootstrap must be a positive integer")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    checked_budgets = _validate_budgets(budgets, ESTIMATION_SIZE)

    groups = []
    private_by_rep: dict[int, list[dict[tuple[Any, ...], dict[str, np.ndarray]]]] = {
        repetition: [] for repetition in range(1, repetitions + 1)
    }
    hashes_by_path: dict[str, str] = {}
    for model_key in selected_pairs:
        for dataset_key in selected_datasets:
            group, private, hashes = _outcomes_for_group(
                directory,
                model_key,
                dataset_key,
                repetitions=repetitions,
                budgets=checked_budgets,
                bootstrap=bootstrap,
                seed=seed,
                alpha=alpha,
            )
            groups.append(group)
            for repetition, private_rows in private.items():
                private_by_rep[repetition].append(private_rows)
            for item in hashes:
                hashes_by_path[item["path"]] = item["sha256"]

    pooled_repetitions = []
    pooled_rows_per_rep = []
    for repetition, entries in private_by_rep.items():
        rows = _pool_private_repetition(
            entries,
            bootstrap=bootstrap,
            seed=seed,
            repetition=repetition,
        )
        pooled_rows_per_rep.extend(rows)
        pooled_repetitions.append({
            "repetition": repetition,
            "budget_rows": [_public_row(row) for row in rows],
        })
    return {
        "analysis": ANALYSIS_NAME,
        "version": ANALYSIS_VERSION,
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "alpha": alpha,
        "decision_metrics": {
            "binary": "C_base >= 1 and C_post == 0",
            "certified": r"$\Delta\tilde{K} \geq 1$",
        },
        "budgets": list(checked_budgets),
        "repetitions": repetitions,
        "bootstrap": bootstrap,
        "source_hashes": [
            {"path": path, "sha256": digest}
            for path, digest in sorted(hashes_by_path.items())
        ],
        "protocol": {
            "stored_rollouts": DEFAULT_ROLLOUTS,
            "greedy_index_included": GREEDY_INDEX,
            "rollout_indices_used": list(range(DEFAULT_ROLLOUTS)),
            "estimation_rollouts": ESTIMATION_SIZE,
            "heldout_rollouts": HELDOUT_SIZE,
            "unused_rollouts": 0,
            "split_seed_parts": ["seed", "model/dataset", "repetition", "fact_key", "endpoint"],
            "matched_budgets": True,
            "e_labels": (
                "Each metric labels every fact using the first k estimation "
                "rollouts: binary requires C_base >= 1 and C_post == 0; "
                "certified requires DeltaKtilde_E >= 1 bit"
            ),
            "h_labels": (
                "Apply the same metric rules independently to all 512 held-out "
                "rollouts for every fact"
            ),
            "disagreement": (
                "E and H labels differ (XOR), including both E-positive/H-negative "
                "and E-negative/H-positive directions"
            ),
            "disagreement_denominator": "all eligible facts for that pair and budget",
            "nominal_iid_coverage": (
                "not guaranteed: each half includes the documented greedy index "
                "0 along with sampled rollouts, so identical-distribution "
                "assumptions for Clopper-Pearson coverage are not established"
            ),
            "greedy_slot_assumption": (
                "index 0 is documented as greedy in the repository generation "
                "protocol and is included as explicitly requested; historical "
                "result metadata does not independently record per-slot policy"
            ),
        },
        "pairs": groups,
        "pooled": {
            "repetitions": pooled_repetitions,
            "summary": {
                "budget_rows": [
                    _public_row(row)
                    for row in _merge_bootstrap_rows(pooled_rows_per_rep)
                ]
            },
        },
    }


def write_artifact(artifact: dict[str, Any], output: Path) -> None:
    """Write a JSON artifact through a same-directory temporary file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate forgetting decisions on independent indexed rollouts."
    )
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--pairs", nargs="+", choices=tuple(BOUNDARY_PAIRS), default=None)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASET_LABELS), default=None)
    parser.add_argument("--budgets", nargs="+", type=_positive_int, default=list(DEFAULT_BUDGETS))
    parser.add_argument("--repetitions", type=_positive_int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--bootstrap", type=_positive_int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = analyze(
        args.directory,
        pairs=args.pairs,
        datasets=args.datasets,
        budgets=args.budgets,
        repetitions=args.repetitions,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    write_artifact(artifact, args.output)


if __name__ == "__main__":
    main()
