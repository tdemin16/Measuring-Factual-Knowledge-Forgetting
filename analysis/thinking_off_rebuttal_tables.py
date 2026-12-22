"""Rebuttal tables: fallback rate and thinking-off robustness of Fig. 5 / Fig. 6b.

Prints three markdown tables, in this order:

1. Share of post-trained rollouts that hit the phase-one length limit and fall
   back to the ``Final answer:`` cue, for the three post-trained runs reported
   in the paper (each in its paper setting).
2. Fig. 5 metrics (share of apparent forgetting overturned when the
   post-trained budget is doubled or quadrupled, averaged over starting
   budgets, and at k_b=1 vs the largest k_p), with thinking off and on.
3. Fig. 6b counts (facts with a certified loss of at least 1 bit, pooled over
   datasets) at matched budgets, with thinking off and on.

For each model, Tables 2 and 3 use a matched pool: the first ``pool`` rollouts
of the base, thinking-off, and thinking-on result files, where ``pool`` is the
smallest rollout count among them (1024 for both models). Table 1 uses every
rollout in each file.
Olmo-3-7B-Think appears only in Table 1: its thinking-off counterpart is a
separate model, not a prompt toggle.
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# Support both ``python analysis/...py`` and ``python -m analysis....``.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.fallback_rate import DATASET_LABELS, DATASET_ORDER, fallback_row
from analysis.knowledge_recovery_scaling import (
    DEFAULT_BUDGETS,
    certified_forgetting_all_facts_summary,
    load_prefix_counts,
    nested_forgetting_recovery,
)


ROOT_1024 = Path("results/results_knowledge_recovery_scaling_1024")
# Camera-ready: Qwen thinking regenerated with --defer_reasoning_stops True.
QWEN_THINK = (
    Path("results/results_knowledge_recovery_scaling_deferred_stops/merged_1024")
    / "{dataset}"
    / "Qwen__Qwen3.5-35B-A3B-Think.post_trained.json"
)
MODES = ("off", "on")
DEFAULT_FIG6B_BUDGETS = (8, 16, 32, 64, 128, 256, 512, 1024)

# Post-trained runs reported in the paper, in their paper settings.
PAPER_RUNS: tuple[dict[str, Any], ...] = (
    {
        "label": "Olmo-3-7B-Think",
        "thinking": False,
        "path": ROOT_1024 / "{dataset}" / "allenai__Olmo-3-7B-Think.post_trained.json",
    },
    {
        "label": "SmolLM3-3B",
        "thinking": False,
        "path": ROOT_1024 / "{dataset}" / "HuggingFaceTB__SmolLM3-3B.post_trained.json",
    },
    {
        "label": "Qwen3.5-35B-A3B",
        "thinking": True,
        "path": QWEN_THINK,
    },
)

MODELS: tuple[dict[str, Any], ...] = (
    {
        "label": "SmolLM3-3B",
        "base": ROOT_1024 / "{dataset}" / "lc-4k-to-32k-step-4000.base.json",
        "off": ROOT_1024 / "{dataset}" / "HuggingFaceTB__SmolLM3-3B.post_trained.json",
        "on": ROOT_1024 / "{dataset}" / "HuggingFaceTB__SmolLM3-3B-Think.post_trained.json",
    },
    {
        "label": "Qwen3.5-35B-A3B",
        "base": ROOT_1024 / "{dataset}" / "Qwen__Qwen3.5-35B-A3B-Base.base.json",
        "off": ROOT_1024 / "{dataset}" / "Qwen__Qwen3.5-35B-A3B.post_trained.json",
        "on": QWEN_THINK,
    },
)


def _path(template: Path, dataset: str) -> Path:
    return Path(str(template).format(dataset=dataset))


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def check_policy(payload: dict[str, Any], path: Path, thinking: bool) -> None:
    """Fail loudly if a result file is incomplete or uses the wrong mode."""
    if not payload.get("complete"):
        raise ValueError(f"Incomplete result file: {path}")
    policy = payload.get("generation_policy") or {}
    if bool(policy.get("enable_thinking")) != thinking:
        raise ValueError(
            f"{path} has enable_thinking={policy.get('enable_thinking')}, "
            f"expected {thinking}"
        )


def budgets_up_to(pool: int) -> tuple[int, ...]:
    """Analysis budgets (powers of two) that fit inside a rollout pool."""
    return tuple(budget for budget in DEFAULT_BUDGETS if budget <= pool)


def fig5_metrics(
    base_counts: np.ndarray, post_counts: np.ndarray, pool: int
) -> dict[str, float]:
    """Mean overturned share at 2x and 4x, and at k_b=1 -> k_p=pool.

    Matches ``plots/knowledge_recovery_scaling.py``: for each multiplier, the
    recovered fraction is averaged over every starting budget that admits it.
    """
    budgets = budgets_up_to(pool)
    records = nested_forgetting_recovery(base_counts, post_counts, pool, budgets)
    by_multiplier: dict[Fraction, list[float]] = {}
    extreme = None
    for record in records:
        baseline = record["baseline_budget"]
        target = record["target_budget"]
        by_multiplier.setdefault(Fraction(target, baseline), []).append(
            float(record["recovered_fraction"])
        )
        if baseline == 1 and target == pool:
            extreme = float(record["recovered_fraction"])
    if extreme is None:
        raise ValueError(f"Pool {pool} is not one of the analysis budgets")
    return {
        "x2": float(np.mean(by_multiplier[Fraction(2)])),
        "x4": float(np.mean(by_multiplier[Fraction(4)])),
        "extreme": extreme,
    }


def fig6b_counts(
    base_prefixes: dict[int, Any], post_prefixes: dict[int, Any], facts: int, pool: int
) -> dict[int, int]:
    """Facts certified to have lost at least 1 bit, at each matched budget."""
    summary = certified_forgetting_all_facts_summary(
        base_prefixes, post_prefixes, facts=facts, budgets=budgets_up_to(pool)
    )
    if summary.get("available") is False:
        raise ValueError(f"Certified summary unavailable: {summary.get('reason')}")
    counts = {}
    for record in summary["records"]:
        (threshold,) = [t for t in record["thresholds"] if t["bits"] == 1]
        counts[int(record["budget"])] = int(threshold["count"])
    return counts


def compute_fallback(
    runs: Iterable[dict[str, Any]] = PAPER_RUNS,
) -> list[dict[str, Any]]:
    """Share of rollouts that hit the phase-one limit, per run and dataset."""
    rows = []
    for run in runs:
        shares = {}
        for dataset in DATASET_ORDER:
            path = _path(run["path"], dataset)
            payload = _load_json(path)
            check_policy(payload, path, run["thinking"])
            shares[dataset] = fallback_row(payload["generation_status_summary"])["share"]
            del payload
        rows.append({"label": run["label"], "shares": shares})
    return rows


def compute(models: Iterable[dict[str, Any]] = MODELS) -> list[dict[str, Any]]:
    """Compute Fig. 5 metrics and Fig. 6b counts per model on a matched pool."""
    results = []
    for model in models:
        payloads = {
            (mode, dataset): _load_json(_path(model[mode], dataset))
            for mode in MODES
            for dataset in DATASET_ORDER
        }
        for (mode, dataset), payload in payloads.items():
            check_policy(payload, _path(model[mode], dataset), mode == "on")
        pool = min(int(payload["num_rollouts"]) for payload in payloads.values())
        del payloads

        fig5: dict[tuple[str, str], dict[str, float]] = {}
        fig6b: dict[tuple[str, str], dict[int, int]] = {}
        for dataset in DATASET_ORDER:
            base = load_prefix_counts(_path(model["base"], dataset), rollout_limit=pool)
            if base.rollouts < pool:
                raise ValueError(f"Base pool smaller than {pool}: {base.path}")
            base_at = base.at(pool)
            for mode in MODES:
                post = load_prefix_counts(_path(model[mode], dataset), rollout_limit=pool)
                if post.fact_keys != base.fact_keys:
                    raise ValueError(f"Facts not aligned: {base.path} vs {post.path}")
                post_at = post.at(pool)
                fig5[(mode, dataset)] = fig5_metrics(base_at.counts, post_at.counts, pool)
                fig6b[(mode, dataset)] = fig6b_counts(
                    base_at.prefix_counts, post_at.prefix_counts,
                    int(base_at.counts.size), pool,
                )
        results.append({
            "label": model["label"],
            "pool": pool,
            "fig5": fig5,
            "fig6b": fig6b,
        })
    return results


def _percent(value: float, digits: int) -> str:
    return f"{100 * value:.{digits}f}"


def format_share(share: float) -> str:
    """Format a rollout share as a percentage, keeping tiny nonzero values visible."""
    if share == 0:
        return "0%"
    if 100 * share < 0.001:
        return "<0.001%"
    return f"{100 * share:.3f}%"


def format_fallback_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | " + " | ".join(DATASET_LABELS[d] for d in DATASET_ORDER) + " |",
        "|---|" + "---|" * len(DATASET_ORDER),
    ]
    for row in rows:
        cells = [format_share(row["shares"][d]) for d in DATASET_ORDER]
        lines.append(f"| {row['label']} | {' | '.join(cells)} |")
    return "\n".join(lines)


def format_fig5_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Model (pool) | Dataset | 2× k_p: off | 2× k_p: on | 4× k_p: off "
        "| 4× k_p: on | k_b=1 → max k_p: off | k_b=1 → max k_p: on |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        for dataset in DATASET_ORDER:
            cells = [
                _percent(result["fig5"][(mode, dataset)][metric], 1)
                for metric in ("x2", "x4", "extreme")
                for mode in MODES
            ]
            lines.append(
                f"| {result['label']} ({result['pool']}) | {DATASET_LABELS[dataset]} "
                f"| {' | '.join(cells)} |"
            )
    return "\n".join(lines)


def format_fig6b_table(
    results: list[dict[str, Any]], budgets: tuple[int, ...] = DEFAULT_FIG6B_BUDGETS
) -> str:
    dataset_header = " / ".join(DATASET_LABELS[d] for d in DATASET_ORDER)
    lines = [
        "| Model | Thinking | "
        + " | ".join(f"k={budget}" for budget in budgets)
        + f" | {dataset_header} at max k |",
        "|---|---|" + "---|" * (len(budgets) + 1),
    ]
    for result in results:
        pool = result["pool"]
        for mode in MODES:
            per_dataset = [result["fig6b"][(mode, d)] for d in DATASET_ORDER]
            cells = [
                str(sum(counts[budget] for counts in per_dataset))
                if budget <= pool else "—"
                for budget in budgets
            ]
            split = " / ".join(str(counts[pool]) for counts in per_dataset)
            lines.append(
                f"| {result['label']} | {mode} | {' | '.join(cells)} | {split} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--fig6b-budgets", nargs="+", type=int, default=list(DEFAULT_FIG6B_BUDGETS)
    )
    args = parser.parse_args()
    print("## Table 1: rollouts hitting the length limit (Final answer: fallback)\n")
    print(format_fallback_table(compute_fallback()))
    results = compute()
    print("\n## Table 2: Fig. 5, % of apparent forgetting overturned\n")
    print(format_fig5_table(results))
    print("\n## Table 3: Fig. 6b, facts certified to have lost at least 1 bit (pooled)\n")
    print(format_fig6b_table(results, tuple(args.fig6b_budgets)))


if __name__ == "__main__":
    main()
