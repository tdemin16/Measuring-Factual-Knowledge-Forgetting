"""Draw the aggregate and nine-panel metric-consistency figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

DEFAULT_INPUT = Path("results/metric_consistency/metric_consistency.json")
DEFAULT_OUTPUT_DIRECTORY = Path("results/metric_consistency")
MODEL_ORDER = ("olmo_3_7b", "smollm3_3b", "qwen3_5_35b_a3b")
DATASET_ORDER = ("entity_questions", "simpleqa_verified", "ikp")


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if payload.get("analysis") != "metric_consistency" or payload.get("version") != 1:
        raise ValueError("Expected a metric-consistency analysis artifact")
    groups = {(g["model_key"], g["dataset_key"]): g for g in payload["groups"]}
    ordered = [groups[(m, d)] for m in MODEL_ORDER for d in DATASET_ORDER]
    budgets = np.asarray(payload["budgets"], dtype=int)
    colors = {"binary": "#4477AA", "certified": "#CC6677"}
    names = {"binary": "Binary forgetting", "certified": r"$\widetilde{\Delta K}\geq 1$"}

    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for metric in ("binary", "certified"):
        values = np.asarray([[s[metric] for s in g["scores"]] for g in ordered])
        ax.plot(budgets, 100 * values.mean(axis=0), color=colors[metric], marker="o", markersize=3, label=names[metric])
    ax.set(xscale="log", xlabel="Estimation budget k", ylabel="Fraction agreeing (%)", ylim=(75, 101))
    ax.set_xticks(budgets[::2], [str(k) for k in budgets[::2]])
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, args.output_directory / "metric_consistency_aggregate.pdf")

    fig, axes = plt.subplots(3, 3, figsize=(8, 5), sharex=True, sharey=True)
    for row, model in enumerate(MODEL_ORDER):
        for column, dataset in enumerate(DATASET_ORDER):
            ax = axes[row, column]
            group = groups[(model, dataset)]
            for metric in ("binary", "certified"):
                ax.plot(budgets, 100 * np.asarray([s[metric] for s in group["scores"]]), color=colors[metric], marker="o", markersize=2, linewidth=1, label=names[metric])
            ax.set_title(f"{group['model']} · {group['dataset']}", fontsize=8)
            ax.set_xscale("log")
            ax.set_ylim(75, 101)
            if row == 2:
                ax.set_xlabel("Estimation budget k")
            if column == 0:
                ax.set_ylabel("Fraction agreeing (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, args.output_directory / "metric_consistency_grid.pdf")


if __name__ == "__main__":
    main()
