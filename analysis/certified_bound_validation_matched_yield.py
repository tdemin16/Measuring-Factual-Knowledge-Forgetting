"""Simulate the matched-budget certified-loss yield for Figure 6c."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.certified_bound_validation import (
    DEFAULT_ALPHA,
    DEFAULT_MATCHED_YIELD_BUDGETS,
    DEFAULT_MATCHED_YIELD_OUTPUT,
    DEFAULT_REPLICATES,
    DEFAULT_SEED,
    build_matched_yield_artifact,
    write_artifact,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p-base", type=float, default=0.5)
    parser.add_argument("--p-post", type=float, default=1e-3)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_MATCHED_YIELD_BUDGETS))
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_MATCHED_YIELD_OUTPUT)
    args = parser.parse_args()
    artifact = build_matched_yield_artifact(
        p_base=args.p_base,
        p_post=args.p_post,
        budgets=args.budgets,
        replicates=args.replicates,
        alpha=args.alpha,
        seed=args.seed,
    )
    write_artifact(artifact, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
