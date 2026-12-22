"""Greedy-free robustness check for the pooled certified-forgetting figure.

Rollout slot 0 of every result file is greedy-decoded; slots 1..1023 are
independent temperature-1 samples.  The paper's Fig. 6b counts, for each
budget k, facts whose certified loss (Clopper--Pearson, alpha=0.025 per
endpoint) is at least one bit using the first k rollouts, so the greedy
rollout is always included.  This script removes the greedy rollout and
recomputes the same curve in two ways:

* ``greedy_free_prefix``: deterministic, uses stochastic rollouts 1..k
  (k <= 1023, the largest greedy-free budget replaces 1024).
* ``bootstrap``: for every replicate, fact, and endpoint, draws k rollouts
  with replacement from the 1023 stochastic rollouts (a Binomial(k, s/1023)
  draw), i.e. observations that are i.i.d. Bernoulli by construction.  We
  report the mean and percentile interval of the pooled count.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.knowledge_recovery_scaling import (
    ALL_FACTS_CERTIFIED_BUDGETS,
    BOUNDARY_PAIRS,
    DEFAULT_DIRECTORY,
    DATASET_LABELS,
    clopper_pearson_lower_bound,
    clopper_pearson_upper_bound,
    endpoint_path,
    load_prefix_counts,
)

ANALYSIS_NAME = "greedy_free_certified_bootstrap"
DEFAULT_OUTPUT = Path(
    "results/knowledge_recovery_scaling/greedy_free_certified_bootstrap.json"
)
DEFAULT_BOOTSTRAPS = 1000
DEFAULT_SEED = 20_261_107
ALPHA = 0.025
BITS = 1.0
GREEDY_SLOT = 0


def certified_one_bit_count(base: np.ndarray, post: np.ndarray, budget: int) -> int:
    """Count facts with certified loss >= ``BITS`` from ``budget`` rollouts."""
    lower = np.asarray(clopper_pearson_lower_bound(base, budget, alpha=ALPHA))
    upper = np.asarray(clopper_pearson_upper_bound(post, budget, alpha=ALPHA))
    certified = (lower > 0.0) & (lower >= upper * 2.0**BITS)
    return int(np.sum(certified))


def certified_lookup(budget: int) -> np.ndarray:
    """Return a (budget+1, budget+1) table: certified[base_count, post_count]."""
    counts = np.arange(budget + 1)
    lower = np.asarray(clopper_pearson_lower_bound(counts, budget, alpha=ALPHA))
    upper = np.asarray(clopper_pearson_upper_bound(counts, budget, alpha=ALPHA))
    return (lower[:, None] > 0.0) & (lower[:, None] >= upper[None, :] * 2.0**BITS)


def _stochastic_outcomes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    loaded = load_prefix_counts(path, budgets=(), include_outcomes=True)
    outcomes = loaded.rollout_outcomes
    assert outcomes is not None
    return outcomes, np.delete(outcomes, GREEDY_SLOT, axis=1)


def analyze_pair(
    base_path: Path,
    post_path: Path,
    budgets: tuple[int, ...],
    bootstraps: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute original, greedy-free-prefix, and bootstrap counts for one pair."""
    base_all, base_stochastic = _stochastic_outcomes(base_path)
    post_all, post_stochastic = _stochastic_outcomes(post_path)
    if base_all.shape != post_all.shape:
        raise ValueError(f"Misaligned endpoints {base_path} and {post_path}")
    facts, pool = base_stochastic.shape

    base_cumulative = np.cumsum(base_all, axis=1)
    post_cumulative = np.cumsum(post_all, axis=1)
    base_free_cumulative = np.cumsum(base_stochastic, axis=1)
    post_free_cumulative = np.cumsum(post_stochastic, axis=1)
    base_rate = base_stochastic.sum(axis=1) / pool
    post_rate = post_stochastic.sum(axis=1) / pool

    original, prefix, prefix_budgets = [], [], []
    replicates = np.empty((bootstraps, len(budgets)), dtype=np.int64)
    for column, budget in enumerate(budgets):
        original.append(certified_one_bit_count(
            base_cumulative[:, budget - 1], post_cumulative[:, budget - 1], budget
        ))
        free_budget = min(budget, pool)
        prefix_budgets.append(free_budget)
        prefix.append(certified_one_bit_count(
            base_free_cumulative[:, free_budget - 1],
            post_free_cumulative[:, free_budget - 1],
            free_budget,
        ))
        table = certified_lookup(budget)
        base_draws = rng.binomial(budget, base_rate, size=(bootstraps, facts))
        post_draws = rng.binomial(budget, post_rate, size=(bootstraps, facts))
        replicates[:, column] = table[base_draws, post_draws].sum(axis=1)

    greedy_only_base = int(np.sum((base_all[:, GREEDY_SLOT] == 1)
                                  & (base_stochastic.sum(axis=1) == 0)))
    greedy_only_post = int(np.sum((post_all[:, GREEDY_SLOT] == 1)
                                  & (post_stochastic.sum(axis=1) == 0)))
    return {
        "facts": int(facts),
        "stochastic_pool": int(pool),
        "original": original,
        "greedy_free_prefix": prefix,
        "greedy_free_prefix_budgets": prefix_budgets,
        "bootstrap_replicates": replicates,
        "greedy_only_correct_facts": {"base": greedy_only_base, "post": greedy_only_post},
    }


def _summary(replicates: np.ndarray) -> dict[str, list[float]]:
    return {
        "mean": replicates.mean(axis=0).tolist(),
        "std": replicates.std(axis=0, ddof=1).tolist(),
        "ci_low": np.percentile(replicates, 2.5, axis=0).tolist(),
        "ci_high": np.percentile(replicates, 97.5, axis=0).tolist(),
    }


def run(
    directory: Path,
    budgets: tuple[int, ...],
    bootstraps: int,
    seed: int,
    models: tuple[str, ...],
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    groups, pooled = [], {}
    for model_key in models:
        pair = BOUNDARY_PAIRS[model_key]
        model_replicates = np.zeros((bootstraps, len(budgets)), dtype=np.int64)
        model_original = np.zeros(len(budgets), dtype=np.int64)
        model_prefix = np.zeros(len(budgets), dtype=np.int64)
        for dataset_key in DATASET_LABELS:
            base = endpoint_path(pair, directory, dataset_key, "base")
            post = endpoint_path(pair, directory, dataset_key, "final")
            print(f"{model_key} / {dataset_key}", flush=True)
            result = analyze_pair(base, post, budgets, bootstraps, rng)
            replicates = result.pop("bootstrap_replicates")
            model_replicates += replicates
            model_original += np.asarray(result["original"])
            model_prefix += np.asarray(result["greedy_free_prefix"])
            groups.append({
                "model_key": model_key,
                "dataset_key": dataset_key,
                "base_path": str(base),
                "post_path": str(post),
                **result,
                "bootstrap": _summary(replicates),
            })
        pooled[model_key] = {
            "label": pair["label"],
            "original": model_original.tolist(),
            "greedy_free_prefix": model_prefix.tolist(),
            "bootstrap": _summary(model_replicates),
            "original_within_bootstrap_ci": [
                bool(low <= value <= high)
                for value, low, high in zip(
                    model_original,
                    np.percentile(model_replicates, 2.5, axis=0),
                    np.percentile(model_replicates, 97.5, axis=0),
                )
            ],
        }
    return {
        "analysis": ANALYSIS_NAME,
        "description": __doc__.strip(),
        "budgets": list(budgets),
        "bootstraps": bootstraps,
        "seed": seed,
        "alpha_per_endpoint": ALPHA,
        "bits": BITS,
        "greedy_slot": GREEDY_SLOT,
        "pooled": pooled,
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--budgets", nargs="+", type=int, default=list(ALL_FACTS_CERTIFIED_BUDGETS)
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(BOUNDARY_PAIRS), default=list(BOUNDARY_PAIRS)
    )
    args = parser.parse_args()
    payload = run(
        args.directory, tuple(args.budgets), args.bootstraps, args.seed, tuple(args.models)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    for model_key, values in payload["pooled"].items():
        print(values["label"])
        for index, budget in enumerate(payload["budgets"]):
            boot = values["bootstrap"]
            print(
                f"  k={budget:>4}  original={values['original'][index]:>4}  "
                f"greedy-free prefix={values['greedy_free_prefix'][index]:>4}  "
                f"bootstrap={boot['mean'][index]:7.1f} "
                f"[{boot['ci_low'][index]:.0f}, {boot['ci_high'][index]:.0f}]"
            )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
