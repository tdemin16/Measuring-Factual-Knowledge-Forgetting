"""Tabulate how often post-trained rollouts hit the phase-one length limit.

Reads only the ``generation_status_summary`` stored in each compact result
file.  A rollout that hits the phase-one limit is either force-finalized with
the ``Final answer:`` cue (``forced``) or also exhausts the short continuation
(``length_invalid``).  Per-rollout statuses are not stored, so the table is an
aggregate per (model, dataset).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


DEFAULT_DIRECTORY = Path("results/results_knowledge_recovery_scaling_1024")
DATASET_ORDER = ("entity_questions", "simpleqa_verified", "ikp")
DATASET_LABELS = {
    "entity_questions": "EQ",
    "simpleqa_verified": "SQA-V",
    "ikp": "IKP",
}


def fallback_row(summary: dict[str, Any]) -> dict[str, Any]:
    """Return length-limit counts and the share of rollouts affected."""
    total = int(summary["total"])
    forced = int(summary.get("forced_count", 0))
    length_invalid = int(summary.get("length_invalid_count", 0))
    hit_limit = forced + length_invalid
    return {
        "total": total,
        "hit_limit": hit_limit,
        "forced": forced,
        "length_invalid": length_invalid,
        "empty_invalid": int(summary.get("empty_invalid_count", 0)),
        "share": hit_limit / total if total else 0.0,
    }


def collect(directory: Path) -> list[dict[str, Any]]:
    """Collect one row per complete post-trained result file."""
    rows = []
    for dataset in DATASET_ORDER:
        for path in sorted((directory / dataset).glob("*.post_trained.json")):
            with path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
            summary = payload.get("generation_status_summary")
            if not payload.get("complete") or not summary:
                print(f"Skipping incomplete {path}", file=sys.stderr)
                continue
            policy = payload.get("generation_policy") or {}
            rows.append({
                "model": path.name.removesuffix(".post_trained.json"),
                "dataset": dataset,
                "enable_thinking": bool(policy.get("enable_thinking")),
                "cue": policy.get("cue"),
                "num_rollouts": payload.get("num_rollouts"),
                **fallback_row(summary),
            })
    return rows


def format_markdown(rows: list[dict[str, Any]]) -> str:
    """Render rows as a markdown table."""
    lines = [
        "| Model | Thinking | Dataset | Rollouts | Hit length limit "
        "| Forced-finalized | Continuation cut off | Share |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {'on' if row['enable_thinking'] else 'off'} "
            f"| {DATASET_LABELS.get(row['dataset'], row['dataset'])} "
            f"| {row['total']:,} | {row['hit_limit']:,} | {row['forced']:,} "
            f"| {row['length_invalid']:,} | {100 * row['share']:.4f}% |"
        )
    return "\n".join(lines)


def _latex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def format_latex(rows: list[dict[str, Any]]) -> str:
    """Render rows as a LaTeX tabular body."""
    lines = [
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"Model & Thinking & Dataset & Hit limit & Forced & Cut off & Share (\%) \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{_latex_escape(row['model'])} & "
            f"{'on' if row['enable_thinking'] else 'off'} & "
            f"{DATASET_LABELS.get(row['dataset'], row['dataset'])} & "
            f"{row['hit_limit']:,} & {row['forced']:,} & "
            f"{row['length_invalid']:,} & {100 * row['share']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines).replace(",", "{,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--latex", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    rows = collect(args.directory)
    print(format_latex(rows) if args.latex else format_markdown(rows))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("w", encoding="utf-8") as stream:
            json.dump({"directory": str(args.directory), "rows": rows}, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
