#!/usr/bin/env python3
"""Re-judge judged K2-Horizon result files after dropping leaked reasoning.

The K2 chat template opens ``<ifm|think_faster>`` but the model often closes
with ``</ifm|think>``, so stored answers can keep their reasoning and substring
exact match can hit inside it.  Every attempt is re-judged with ``judge.py``'s
exact-match rule on the text after the first K2 close marker
(``answer_for_judging``).  Stored answers are unchanged; labels, results and
per-fact summaries are rewritten in place.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.judge_utils import (
    K2_LEAKED_REASONING_CUT,
    answer_for_judging,
    answer_judging_mode,
    greedy_label_is_correct,
    is_correct_greedy,
    summarize_attempts,
)

EXACT_MATCH_AGGREGATION = "correct if any sampled answer is greedily matched"


def rejudge(path: Path) -> dict[str, int]:
    """Rewrite one judged K2 file in place; return per-attempt flip counts."""
    with path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    assert payload["complete"] is True, path
    assert payload["aggregation"] == EXACT_MATCH_AGGREGATION, path
    mode = answer_judging_mode(payload["generation_policy"])
    assert mode == K2_LEAKED_REASONING_CUT, path

    flips = {"to_correct": 0, "to_wrong": 0}
    for sample in payload["samples"]:
        for attempt in sample["attempts"]:
            label = is_correct_greedy(
                answer_for_judging(attempt["model_answer"], mode),
                sample["answer"],
                sample,
            )
            result = int(greedy_label_is_correct(label))
            if result != attempt["result"]:
                flips["to_correct" if result else "to_wrong"] += 1
            attempt.update(judge_label=label, greedy_label=label, result=result)
        sample.update(summarize_attempts(sample["attempts"]))
    payload["answer_judging"] = mode

    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp)
    os.replace(tmp_path, path)
    return flips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path, flips in zip(args.paths, pool.map(rejudge, args.paths)):
            print(f"{path}: {flips['to_wrong']} correct -> wrong, "
                  f"{flips['to_correct']} wrong -> correct", flush=True)


if __name__ == "__main__":
    main()
