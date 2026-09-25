#!/usr/bin/env python3
"""Merge adjacent correctness-labelled rollout result blocks."""

from __future__ import annotations

import argparse
import os
import sys

if __name__ == "__main__" and __package__ is None:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.compact_rollout_results import merge_compact_rollout_blocks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = merge_compact_rollout_blocks(args.prefix, args.suffix, args.output)
    print(
        f"Wrote {args.output} with {result['num_rollouts']} correctness-only rollouts."
    )


if __name__ == "__main__":
    main()
