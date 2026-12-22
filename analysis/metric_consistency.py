"""Measure agreement of forgetting labels across disjoint rollout halves.

Implements the experiment in Appendix C.5 (Figures 7 and 11). Each repeat
independently permutes the 1024 endpoint outcomes for every fact, then takes
two disjoint groups of k outcomes at each requested budget.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.knowledge_recovery_scaling import (
    BOUNDARY_PAIRS,
    endpoint_path,
    DATASET_LABELS,
    clopper_pearson_lower_bound,
    clopper_pearson_upper_bound,
    load_prefix_counts,
)

DEFAULT_DIRECTORY = Path("results/results_knowledge_recovery_scaling_1024")
DEFAULT_OUTPUT = Path("results/metric_consistency/metric_consistency.json")
DEFAULT_BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def labels(base: np.ndarray, final: np.ndarray, budget: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Binary and one-bit certified loss labels for aligned fact counts."""
    binary = (base > 0) & (final == 0)
    lower = np.asarray(clopper_pearson_lower_bound(base, budget, alpha / 2))
    upper = np.asarray(clopper_pearson_upper_bound(final, budget, alpha / 2))
    certified = lower >= 2.0 * upper
    return binary, certified


def analyze_pair(
    base: np.ndarray,
    final: np.ndarray,
    budgets: tuple[int, ...],
    repeats: int,
    seed: int,
    alpha: float,
) -> list[dict[str, float | int]]:
    if base.shape != final.shape or base.ndim != 2:
        raise ValueError("Endpoint outcome matrices must have the same two-dimensional shape")
    if not budgets or min(budgets) < 1 or max(budgets) * 2 > base.shape[1]:
        raise ValueError("Each budget needs two disjoint groups of rollouts")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rng = np.random.default_rng(seed)
    scores = {budget: {"binary": [], "certified": []} for budget in budgets}
    for _ in range(repeats):
        shuffled_base = rng.permuted(base, axis=1)
        shuffled_final = rng.permuted(final, axis=1)
        base_prefix = np.cumsum(shuffled_base, axis=1, dtype=np.int64)
        final_prefix = np.cumsum(shuffled_final, axis=1, dtype=np.int64)
        for budget in budgets:
            base_a = base_prefix[:, budget - 1]
            final_a = final_prefix[:, budget - 1]
            base_b = base_prefix[:, 2 * budget - 1] - base_a
            final_b = final_prefix[:, 2 * budget - 1] - final_a
            first = labels(base_a, final_a, budget, alpha)
            second = labels(base_b, final_b, budget, alpha)
            for name, a, b in zip(("binary", "certified"), first, second):
                scores[budget][name].append(float(np.mean(a == b)))
    return [
        {
            "budget": budget,
            "binary": float(np.mean(scores[budget]["binary"])),
            "certified": float(np.mean(scores[budget]["certified"])),
        }
        for budget in budgets
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    budgets = tuple(args.budgets)
    if not 0 < args.alpha < 1:
        parser.error("--alpha must lie between zero and one")
    groups = []
    rng = np.random.default_rng(args.seed)
    for model_key, spec in BOUNDARY_PAIRS.items():
        for dataset_key, dataset_label in DATASET_LABELS.items():
            paths = [
                endpoint_path(spec, args.directory, dataset_key, endpoint)
                for endpoint in ("base", "final")
            ]
            endpoints = [load_prefix_counts(path, budgets=(), include_outcomes=True) for path in paths]
            if endpoints[0].fact_keys != endpoints[1].fact_keys:
                raise ValueError(f"Endpoint facts are not aligned: {paths}")
            base, final = (item.rollout_outcomes for item in endpoints)
            assert base is not None and final is not None
            groups.append({
                "model_key": model_key,
                "model": spec["label"],
                "dataset_key": dataset_key,
                "dataset": dataset_label,
                "facts": int(base.shape[0]),
                "scores": analyze_pair(base, final, budgets, args.repeats, int(rng.integers(2**32)), args.alpha),
            })
    payload = {
        "analysis": "metric_consistency",
        "version": 1,
        "budgets": list(budgets),
        "repeats": args.repeats,
        "seed": args.seed,
        "alpha": args.alpha,
        "groups": groups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
