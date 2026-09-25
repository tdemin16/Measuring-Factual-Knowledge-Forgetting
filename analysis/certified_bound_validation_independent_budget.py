"""Generate the independent-budget certified-bound grid artifact.

This entry point is intentionally separate from the larger synthetic
validation sweep in :mod:`analysis.certified_bound_validation`.  It only
simulates the 3 x 4 x 4 budget grid needed for the appendix analysis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support both ``python analysis/...py`` and ``python -m analysis....``.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.certified_bound_validation import (
    DEFAULT_ALPHA,
    DEFAULT_INDEPENDENT_BUDGET_OUTPUT,
    DEFAULT_INDEPENDENT_BUDGETS,
    DEFAULT_INDEPENDENT_P_POST,
    DEFAULT_REPLICATES,
    DEFAULT_SEED,
    build_independent_budget_artifact,
    write_artifact,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Simulate independent base/post rollout budgets and write the "
            "certified-bound grid artifact."
        )
    )
    parser.add_argument("--p-base", type=float, default=0.5)
    parser.add_argument(
        "--p-post",
        type=float,
        nargs="+",
        default=list(DEFAULT_INDEPENDENT_P_POST),
        help="Post-training probabilities, one artifact cell per value.",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=list(DEFAULT_INDEPENDENT_BUDGETS),
        help="Strictly increasing base and post budget values.",
    )
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_INDEPENDENT_BUDGET_OUTPUT
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = build_independent_budget_artifact(
        p_base=args.p_base,
        p_post_grid=args.p_post,
        budgets=args.budgets,
        replicates=args.replicates,
        alpha=args.alpha,
        seed=args.seed,
    )
    write_artifact(artifact, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
