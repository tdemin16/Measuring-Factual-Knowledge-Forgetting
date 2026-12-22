"""False certifications of the certified knowledge loss across many facts.

Proposition 1 bounds the error of one fact.  This analysis quantifies how many
of the facts counted as losing at least ``b`` bits are false certifications
(true loss below ``b``):

* ``exact``: exact probability of a false certification for a single fact at
  fixed true probabilities, by summing over all binomial outcomes.
* ``calibrated``: parametric simulation calibrated to the observed 1024-rollout
  counts of every fact, drawing true probabilities from the Beta(c + a, n - c + a)
  posterior (a = 0.5 is the Jeffreys prior).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.knowledge_recovery_scaling import (
    BOUNDARY_PAIRS,
    CERTIFIED_REMOVAL_ALPHA,
    DATASET_LABELS,
    DEFAULT_DIRECTORY,
    clopper_pearson_lower_bound,
    clopper_pearson_upper_bound,
    endpoint_path,
    load_prefix_counts,
)

POOL = 1024
BITS = 1
BUDGETS = (64, 256, 1024)
PRIORS = (0.1, 0.5, 1.0)
EXACT_BASE_PROBABILITIES = (0.05, 0.2, 0.5, 0.9)
EXACT_LOSSES = (0.0, 0.5, 0.9, 0.99)
NEAR_THRESHOLD = 0.1
REPLICATES = 500
SEED = 20_261_109
OUTPUT = Path("results/certified_multiplicity_simulation/certified_multiplicity_simulation.json")


def certified_bits(base: np.ndarray, post: np.ndarray, budget: int) -> np.ndarray:
    """Certified loss log2(l_b / u_p), -inf when the base lower bound is zero."""
    lower = clopper_pearson_lower_bound(base, budget, CERTIFIED_REMOVAL_ALPHA)
    upper = clopper_pearson_upper_bound(post, budget, CERTIFIED_REMOVAL_ALPHA)
    with np.errstate(divide="ignore"):
        return np.log2(lower / upper)


def exact_false_certification() -> list[dict]:
    records = []
    for budget in (64, POOL):
        outcomes = np.arange(budget + 1)
        certified = certified_bits(outcomes[:, None], outcomes[None, :], budget) >= BITS
        for base_probability in EXACT_BASE_PROBABILITIES:
            for loss in EXACT_LOSSES:
                joint = np.outer(
                    binom.pmf(outcomes, budget, base_probability),
                    binom.pmf(outcomes, budget, base_probability / 2.0**loss),
                )
                records.append({
                    "budget": budget, "p_b": base_probability, "delta_k": loss,
                    "false_certification_probability": float(joint[certified].sum()),
                })
    return records


def load_model_counts(model_key: str, directory: Path) -> tuple[np.ndarray, np.ndarray]:
    spec = BOUNDARY_PAIRS[model_key]
    base, post = [], []
    for dataset_key in DATASET_LABELS:
        prefixes = [load_prefix_counts(endpoint_path(spec, directory, dataset_key, label), (POOL,))
                    for label in ("base", "final")]
        assert all(prefix.rollouts == POOL for prefix in prefixes)
        assert prefixes[0].fact_keys == prefixes[1].fact_keys
        base.append(prefixes[0].counts_by_budget[POOL])
        post.append(prefixes[1].counts_by_budget[POOL])
    return np.concatenate(base), np.concatenate(post)


def calibrated_simulation(base: np.ndarray, post: np.ndarray, prior: float, budget: int,
                          rng: np.random.Generator) -> dict:
    certified, false, near, below = [], [], [], []
    for _ in range(REPLICATES):
        base_probability = rng.beta(base + prior, POOL - base + prior)
        post_probability = rng.beta(post + prior, POOL - post + prior)
        loss = np.log2(base_probability / post_probability)
        bound = certified_bits(rng.binomial(budget, base_probability),
                               rng.binomial(budget, post_probability), budget)
        selected = bound >= BITS
        certified.append(selected.sum())
        false.append((selected & (loss < BITS)).sum())
        below.append((loss < BITS).sum())
        near.append(((loss >= BITS - NEAR_THRESHOLD) & (loss < BITS)).sum())
    certified, false = np.asarray(certified), np.asarray(false)
    return {
        "prior": prior, "budget": budget, "replicates": REPLICATES,
        "mean_certified": float(certified.mean()),
        "mean_false_certifications": float(false.mean()),
        "false_discovery_proportion": float(false.sum() / certified.sum()),
        "per_fact_false_rate": float(false.mean() / base.size),
        "probability_any_false": float(np.mean(false > 0)),
        "mean_facts_below_threshold": float(np.mean(below)),
        "mean_facts_near_threshold": float(np.mean(near)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    calibrated = {}
    for model_key, spec in BOUNDARY_PAIRS.items():
        base, post = load_model_counts(model_key, args.directory)
        observed = int(np.sum(certified_bits(base, post, POOL) >= BITS))
        calibrated[model_key] = {
            "label": spec["label"], "facts": int(base.size), "observed_certified": observed,
            "records": [calibrated_simulation(base, post, prior, budget, rng)
                        for prior in PRIORS for budget in BUDGETS],
        }
        print(model_key, base.size, observed, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "alpha": 2 * CERTIFIED_REMOVAL_ALPHA, "bits": BITS, "seed": SEED,
        "exact": exact_false_certification(), "calibrated": calibrated,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
