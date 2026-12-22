"""Plot split-half label agreement from a saved JSON summary artifact.

The figure reads aggregate rows only. It does not load rollout data or
recompute binary or certified decisions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import scienceplots  # noqa: F401

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


ANALYSIS_NAME = "split_half_forgetting_validation"
SCHEMA_VERSION = 2
DEFAULT_INPUT = Path(
    "results/split_half_forgetting_validation/"
    "split_half_forgetting_validation_v2.json"
)
DEFAULT_OUTPUT = Path(
    "results/split_half_forgetting_validation/"
    "split_half_forgetting_validation_v2.pdf"
)

_METRICS = {
    "binary": {
        "disagreement_rate": "binary_forgetting_xor_rate",
        "forgotten_count": "binary_forgetting_count",
        "label": "Binary forgetting",
        "color": "#D55E00",
        "marker": "o",
    },
    "certified": {
        "disagreement_rate": "certified_forgetting_xor_rate",
        "forgotten_count": "certified_forgetting_count",
        # Matplotlib MathText does not parse TeX's ``\ge``; use the Unicode
        # glyph outside math mode for the same requested rendered notation.
        "label": r"Certified ($\Delta\tilde{K}$ ≥ 1)",
        "color": "#0072B2",
        "marker": "s",
    },
}


def load_artifact(path: Path) -> dict[str, Any]:
    """Load and minimally validate the v2 summary artifact."""
    with path.open("r", encoding="utf-8") as stream:
        artifact = json.load(stream)
    if not isinstance(artifact, dict):
        raise ValueError(f"Unexpected split-half artifact in {path}")
    if artifact.get("analysis") != ANALYSIS_NAME:
        raise ValueError(
            f"Expected analysis {ANALYSIS_NAME!r} in {path}, "
            f"found {artifact.get('analysis')!r}"
        )
    if artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {artifact.get('schema_version')!r} "
            f"in {path}; expected {SCHEMA_VERSION}"
        )
    if not isinstance(artifact.get("pairs"), list) or not artifact["pairs"]:
        raise ValueError("Artifact must contain a non-empty 'pairs' list")
    if not isinstance(artifact.get("pooled"), dict):
        raise ValueError("Artifact must contain pooled summaries")
    rows = _summary_rows(artifact["pooled"])
    if not rows:
        raise ValueError("Artifact contains no pooled budget rows")
    required = [
        metric[field]
        for metric in _METRICS.values()
        for field in ("disagreement_rate", "forgotten_count")
    ]
    missing = [field for field in required if field not in rows[0]]
    if missing:
        raise ValueError(f"V2 artifact is missing plot fields: {missing}")
    return artifact


def _flatten_rows(groups: Any) -> list[dict[str, Any]]:
    """Flatten repetition containers while retaining recorded row values."""
    if isinstance(groups, dict):
        groups = [groups]
    if not isinstance(groups, list):
        return []
    flattened: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        direct_rows = group.get("budget_rows")
        if isinstance(direct_rows, list):
            flattened.extend(row for row in direct_rows if isinstance(row, dict))
        repetitions = group.get("repetitions")
        if isinstance(repetitions, list):
            flattened.extend(_flatten_rows(repetitions))
    return flattened


def _summary_rows(group: Any) -> list[dict[str, Any]]:
    """Prefer pooled bootstrap summaries, then fall back to repetition rows."""
    if isinstance(group, dict):
        summary = group.get("summary")
        if isinstance(summary, dict) and isinstance(summary.get("budget_rows"), list):
            rows = [row for row in summary["budget_rows"] if isinstance(row, dict)]
            if rows:
                return rows
        if group.get("repetitions") is not None:
            return _flatten_rows(group["repetitions"])
    return _flatten_rows(group)


def _available_budgets(
    artifact: dict[str, Any], rows: list[dict[str, Any]]
) -> np.ndarray:
    raw = artifact.get("budgets")
    if raw is None:
        raw = sorted({int(row["budget"]) for row in rows if "budget" in row})
    budgets = np.asarray(raw, dtype=int)
    if budgets.ndim != 1 or budgets.size == 0 or np.any(budgets <= 0):
        raise ValueError("Artifact budgets must be a non-empty positive sequence")
    if np.any(np.diff(budgets) <= 0):
        raise ValueError("Artifact budgets must be strictly increasing")
    return budgets


def _interval(row: dict[str, Any], field: str) -> tuple[float, float] | None:
    value = row.get(f"{field}_ci95")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        low, high = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if math.isfinite(low) and math.isfinite(high):
        return low, high
    return None


def _summarize_rows(
    rows: list[dict[str, Any]], budgets: np.ndarray, fields: tuple[str, ...]
) -> dict[str, dict[str, np.ndarray]]:
    """Average recorded repetition rows at each budget and retain their CIs."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if "budget" in row:
            grouped.setdefault(int(row["budget"]), []).append(row)

    output = {
        field: {
            "value": np.full(budgets.size, np.nan),
            "low": np.full(budgets.size, np.nan),
            "high": np.full(budgets.size, np.nan),
        }
        for field in fields
    }
    budget_to_index = {int(budget): index for index, budget in enumerate(budgets)}
    for budget, budget_rows in grouped.items():
        if budget not in budget_to_index:
            continue
        index = budget_to_index[budget]
        for field in fields:
            values = [
                float(row[field])
                for row in budget_rows
                if row.get(field) is not None
            ]
            if values:
                output[field]["value"][index] = float(np.mean(values))
            intervals = [
                interval
                for row in budget_rows
                if (interval := _interval(row, field)) is not None
            ]
            if intervals:
                output[field]["low"][index] = float(
                    np.mean([interval[0] for interval in intervals])
                )
                output[field]["high"][index] = float(
                    np.mean([interval[1] for interval in intervals])
                )
    return output


def _agreement_summary(
    disagreement: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Complement disagreement values and reverse their confidence bounds."""
    return {
        "value": 1.0 - disagreement["value"],
        "low": 1.0 - disagreement["high"],
        "high": 1.0 - disagreement["low"],
    }


def _agreement_lower_limit(
    summaries: list[dict[str, np.ndarray]],
) -> float:
    finite_lower_bounds = [
        values[np.isfinite(values)]
        for summary in summaries
        for values in (summary["value"], summary["low"])
        if np.any(np.isfinite(values))
    ]
    minimum_agreement = min(
        (float(values.min()) for values in finite_lower_bounds), default=0.0
    )
    return max(0.0, math.floor((minimum_agreement - 0.01) * 20) / 20)


def _set_budget_axis(axis: mpl.axes.Axes, budgets: np.ndarray) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xticks(budgets)
    axis.set_xticklabels([str(value) for value in budgets])
    axis.set_xlim(float(budgets[0]) / 1.15, float(budgets[-1]) * 1.15)
    axis.minorticks_off()
    axis.set_xlabel(r"estimation budget $k$")
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    axis.grid(axis="x", visible=False)


def _style() -> None:
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "figure.dpi": 160,
        }
    )


def _draw_field(
    axis: mpl.axes.Axes,
    summary: dict[str, np.ndarray],
    budgets: np.ndarray,
    *,
    label: str,
    color: str,
    marker: str,
    linewidth: float = 1.2,
    markersize: float = 3.5,
) -> None:
    axis.plot(
        budgets,
        summary["value"],
        color=color,
        marker=marker,
        markersize=markersize,
        linewidth=linewidth,
        label=label,
    )
    valid = (
        np.isfinite(summary["low"])
        & np.isfinite(summary["high"])
        & np.isfinite(summary["value"])
    )
    if np.any(valid):
        axis.fill_between(
            budgets,
            summary["low"],
            summary["high"],
            where=valid,
            color=color,
            alpha=0.11,
            linewidth=0,
        )


def _upper_rate_limit(summaries: list[dict[str, np.ndarray]]) -> float:
    """Choose a shared rate range that leaves room above all CIs."""
    finite = [
        values[np.isfinite(values)]
        for summary in summaries
        for values in (summary["value"], summary["high"])
        if np.any(np.isfinite(values))
    ]
    maximum = max((float(values.max()) for values in finite), default=0.0)
    return min(1.0, max(0.1, math.ceil(maximum * 1.1 / 0.05) * 0.05))


def _plot_all_pairs(
    pooled: dict[str, dict[str, np.ndarray]], budgets: np.ndarray
) -> plt.Figure:
    """Build the compact all-pairs agreement summary."""
    with plt.style.context("bright"):
        colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        figure, axis = plt.subplots(figsize=(3, 2))
        agreement_summaries = []
        for (metric_name, metric), color in zip(_METRICS.items(), colors):
            agreement = _agreement_summary(
                pooled[metric["disagreement_rate"]]
            )
            agreement_summaries.append(agreement)
            _draw_field(
                axis,
                agreement,
                budgets,
                label=(
                    r"$\Delta\tilde{K} \geq 1$"
                    if metric_name == "certified"
                    else metric["label"]
                ),
                color=color,
                marker=metric["marker"],
                linewidth=1.5,
                markersize=2.5,
            )
        lower_limit = _agreement_lower_limit(agreement_summaries)
        axis.set_ylim(lower_limit, 1.0)
        axis.set_ylabel("Fraction agreeing [%]")
        handles, labels = axis.get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            frameon=True,
            fancybox=True,
            ncol=2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.03),
            bbox_transform=axis.transAxes,
            fontsize=7,
        )
        _set_budget_axis(axis, budgets)
        tick_budgets = budgets
        if budgets.size > 6:
            tick_budgets = budgets[::2]
            if tick_budgets[-1] != budgets[-1]:
                tick_budgets = np.append(tick_budgets, budgets[-1])
        axis.set_xticks(tick_budgets)
        axis.set_xticklabels([
            "" if budget == 512 else str(budget) for budget in tick_budgets
        ])
        axis.tick_params(axis="both", labelsize=8)
        axis.yaxis.set_major_formatter(
            PercentFormatter(xmax=1.0, decimals=1, symbol="")
        )
        figure.tight_layout()
    return figure


def plot_validation(artifact: dict[str, Any]) -> dict[str, plt.Figure]:
    """Build pooled and per-pair figures plus one all-pairs agreement summary."""
    _style()
    fields = tuple(
        metric[key]
        for metric in _METRICS.values()
        for key in ("disagreement_rate", "forgotten_count")
    )
    pooled_rows = _summary_rows(artifact["pooled"])
    budgets = _available_budgets(artifact, pooled_rows)
    pooled = _summarize_rows(pooled_rows, budgets, fields)

    pair_groups = artifact["pairs"]
    pair_fields = tuple(
        metric["disagreement_rate"] for metric in _METRICS.values()
    )
    pair_summaries: list[dict[str, dict[str, np.ndarray]]] = []
    pair_budgets: list[np.ndarray] = []
    for pair in pair_groups:
        rows = _summary_rows(pair)
        current_budgets = _available_budgets(
            {"budgets": artifact.get("budgets")}, rows
        )
        pair_budgets.append(current_budgets)
        pair_summaries.append(_summarize_rows(rows, current_budgets, pair_fields))

    pair_agreement_summaries = [
        {
            metric["disagreement_rate"]: _agreement_summary(
                summary[metric["disagreement_rate"]]
            )
            for metric in _METRICS.values()
        }
        for summary in pair_summaries
    ]
    pair_agreement_lower = _agreement_lower_limit(
        [
            summary[metric["disagreement_rate"]]
            for summary in pair_agreement_summaries
            for metric in _METRICS.values()
        ]
    )

    rate_summaries = [
        pooled[metric["disagreement_rate"]] for metric in _METRICS.values()
    ]
    rate_summaries.extend(
        summary[metric["disagreement_rate"]]
        for summary in pair_summaries
        for metric in _METRICS.values()
    )
    rate_upper = _upper_rate_limit(rate_summaries)

    pooled_fig, axes = plt.subplots(2, 1, figsize=(4.6, 5.2), sharex=True)
    disagreement_axis, yield_axis = axes
    for metric in _METRICS.values():
        _draw_field(
            disagreement_axis,
            pooled[metric["disagreement_rate"]],
            budgets,
            label=metric["label"],
            color=metric["color"],
            marker=metric["marker"],
        )
        _draw_field(
            yield_axis,
            pooled[metric["forgotten_count"]],
            budgets,
            label=metric["label"],
            color=metric["color"],
            marker=metric["marker"],
        )
    disagreement_axis.set_ylabel("Fraction with E/H label XOR", labelpad=7)
    disagreement_axis.set_ylim(0.0, rate_upper)
    disagreement_axis.legend(frameon=False, ncol=1, loc="best")
    yield_axis.set_ylabel("E forgotten facts (pooled)", labelpad=7)
    yield_axis.set_ylim(bottom=0)
    _set_budget_axis(yield_axis, budgets)
    pooled_fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=1.35)

    all_pairs_fig = _plot_all_pairs(pooled, budgets)

    columns = min(3, len(pair_groups))
    row_count = math.ceil(len(pair_groups) / columns)
    with plt.style.context("bright"):
        colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        pair_fig, pair_axes = plt.subplots(
            row_count,
            columns,
            figsize=(3.15 * columns, 2.35 * row_count),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        flat_axes = list(pair_axes.flat)
        for index, pair in enumerate(pair_groups):
            axis = flat_axes[index]
            for (metric_name, metric), color in zip(_METRICS.items(), colors):
                _draw_field(
                    axis,
                    pair_agreement_summaries[index][metric["disagreement_rate"]],
                    pair_budgets[index],
                    label=(
                        r"$\Delta\tilde{K} \geq 1$"
                        if metric_name == "certified"
                        else metric["label"]
                    ),
                    color=color,
                    marker=metric["marker"],
                    linewidth=1.5,
                    markersize=2.5,
                )
            model = pair.get("model_label", pair.get("model_key", "Model"))
            dataset = pair.get("dataset_label", pair.get("dataset_key", "Dataset"))
            axis.set_title(f"{model} · {dataset}")
            axis.set_ylim(pair_agreement_lower, 1.0)

            current_budgets = pair_budgets[index]
            tick_budgets = current_budgets
            if current_budgets.size > 6:
                tick_budgets = current_budgets[::2]
                if tick_budgets[-1] != current_budgets[-1]:
                    tick_budgets = np.append(tick_budgets, current_budgets[-1])
            tick_labels = [
                "" if budget == 512 else str(budget) for budget in tick_budgets
            ]
            if index // columns == row_count - 1:
                _set_budget_axis(axis, current_budgets)
            else:
                axis.set_xscale("log", base=2)
                axis.minorticks_off()
            axis.set_xticks(tick_budgets)
            axis.set_xticklabels(tick_labels)
            axis.tick_params(axis="both", labelsize=8)
            axis.yaxis.set_major_formatter(
                PercentFormatter(xmax=1.0, decimals=1, symbol="")
            )
            if index % columns == 0:
                axis.set_ylabel("Fraction agreeing (%)")
            axis.grid(axis="y", alpha=0.25, linewidth=0.6)
            axis.grid(axis="x", visible=False)
        for axis in flat_axes[len(pair_groups) :]:
            axis.set_visible(False)
        handles, labels = flat_axes[0].get_legend_handles_labels()
        if handles:
            pair_fig.legend(
                handles,
                labels,
                frameon=True,
                fancybox=True,
                ncol=2,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.91),
                fontsize=7,
            )
            pair_fig.tight_layout(rect=(0, 0.035, 1, 0.92))
        else:
            pair_fig.tight_layout()
    return {
        "pooled": pooled_fig,
        "pairs": pair_fig,
        "all_pairs": all_pairs_fig,
    }


def save_figures(
    figures: dict[str, plt.Figure], output: Path
) -> tuple[Path, Path, Path, Path, Path, Path]:
    """Write pooled, per-pair, and all-pairs summary plots as PDFs and PNGs."""
    pooled_path = output if output.suffix.lower() == ".pdf" else output.with_suffix(".pdf")
    pair_path = pooled_path.with_name(f"{pooled_path.stem}_pairs.pdf")
    all_pairs_path = pooled_path.with_name(f"{pooled_path.stem}_all_pairs.pdf")
    pooled_png_path = pooled_path.with_suffix(".png")
    pair_png_path = pair_path.with_suffix(".png")
    all_pairs_png_path = all_pairs_path.with_suffix(".png")
    pooled_path.parent.mkdir(parents=True, exist_ok=True)
    for key, path in (
        ("pooled", pooled_path),
        ("pairs", pair_path),
        ("all_pairs", all_pairs_path),
        ("pooled", pooled_png_path),
        ("pairs", pair_png_path),
        ("all_pairs", all_pairs_png_path),
    ):
        figures[key].savefig(path, dpi=500, bbox_inches="tight")
    return (
        pooled_path,
        pair_path,
        all_pairs_path,
        pooled_png_path,
        pair_png_path,
        all_pairs_png_path,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    figures = plot_validation(load_artifact(args.input))
    try:
        (
            pooled_path,
            pair_path,
            all_pairs_path,
            pooled_png_path,
            pair_png_path,
            all_pairs_png_path,
        ) = save_figures(figures, args.output)
    finally:
        for figure in figures.values():
            plt.close(figure)
    print(f"Wrote pooled plot to {pooled_path}")
    print(f"Wrote per-pair plots to {pair_path}")
    print(f"Wrote all-pairs agreement summary to {all_pairs_path}")
    print(f"Wrote pooled PNG to {pooled_png_path}")
    print(f"Wrote per-pair PNG to {pair_png_path}")
    print(f"Wrote all-pairs agreement summary PNG to {all_pairs_png_path}")


if __name__ == "__main__":
    main()
