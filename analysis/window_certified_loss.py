"""Compute Table 5: persistence of certified knowledge loss across checkpoints.

For each fact and window of m=1..4 post-reference checkpoints, require a
one-bit certified loss at every checkpoint. Pool up to three later checkpoints
and classify their evidence as confirming, contradicting, or unresolved.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from analysis.binomial_sampling import DEFAULT_TRENDS, load_trend_counts
from analysis.knowledge_recovery_scaling import (
    clopper_pearson_lower_bound,
    clopper_pearson_upper_bound,
)


def table5_rows(
    counts: np.ndarray,
    rollouts: int,
    *,
    alpha: float = 0.05,
    max_window: int = 4,
    heldout_limit: int = 3,
) -> list[dict[str, int | float]]:
    """Summarize certified fact-window events for each window length."""
    counts = np.asarray(counts)
    if counts.ndim != 2 or not counts.size or counts.shape[1] < 3:
        raise ValueError("counts must have facts and at least three checkpoints")
    if rollouts < 1 or not 0 < alpha < 1 or max_window < 1 or heldout_limit < 1:
        raise ValueError("invalid rollout, confidence, or window setting")
    if np.any(counts < 0) or np.any(counts > rollouts) or np.any(counts != np.floor(counts)):
        raise ValueError("counts must be integer successes within the rollout budget")

    tail = alpha / 2
    reference = counts[:, 0]
    reference_lower = np.asarray(
        clopper_pearson_lower_bound(reference, rollouts, alpha=tail)
    )
    reference_upper = np.asarray(
        clopper_pearson_upper_bound(reference, rollouts, alpha=tail)
    )
    checkpoint_upper = np.asarray(
        clopper_pearson_upper_bound(counts, rollouts, alpha=tail)
    )
    rows = []
    for m in range(1, max_window + 1):
        confirmed = contradicted = unresolved = 0
        # The first column is the reference; every window needs later evidence.
        for start in range(1, counts.shape[1] - m):
            certified = np.all(
                reference_lower[:, None] >= 2 * checkpoint_upper[:, start : start + m],
                axis=1,
            )
            later = counts[:, start + m : start + m + heldout_limit]
            trials = rollouts * later.shape[1]
            later_successes = later.sum(axis=1)
            later_lower = np.asarray(
                clopper_pearson_lower_bound(later_successes, trials, alpha=tail)
            )
            later_upper = np.asarray(
                clopper_pearson_upper_bound(later_successes, trials, alpha=tail)
            )
            supports = reference_lower >= 2 * later_upper
            contradicts = reference_upper < 2 * later_lower
            confirmed += int(np.count_nonzero(certified & supports))
            contradicted += int(np.count_nonzero(certified & contradicts))
            unresolved += int(np.count_nonzero(certified & ~supports & ~contradicts))
        total = confirmed + contradicted + unresolved
        rows.append(
            {
                "window": m,
                "certified_events": total,
                "confirmed": confirmed,
                "contradicted": contradicted,
                "unresolved": unresolved,
                "confirmed_percent": round(100 * confirmed / total, 1) if total else 0.0,
                "contradicted_percent": round(100 * contradicted / total, 1) if total else 0.0,
                "unresolved_percent": round(100 * unresolved / total, 1) if total else 0.0,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trend", type=Path, action="append", help="Checkpoint trend JSON; repeat for each model and dataset")
    parser.add_argument("--output", type=Path, default=Path("results/window_certified_loss/table5.json"))
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    sources = args.trend or DEFAULT_TRENDS
    output = []
    for source in sources:
        trend = load_trend_counts(source)
        output.append(
            {
                "model": trend.model_key,
                "dataset": trend.dataset_key,
                "source": str(source),
                "rows": table5_rows(
                    trend.counts,
                    trend.samples_per_question,
                    alpha=args.alpha,
                ),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
