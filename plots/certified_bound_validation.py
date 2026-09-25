"""Plot the synthetic certified-bound validation artifact.

The plotting layer consumes the JSON artifact produced by
``analysis/certified_bound_validation.py``. The matched-yield figure replays
its recorded seed and replicate count to recover integer-bit bins that the
compact artifact does not store.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib as mpl
import scienceplots

mpl.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

ANALYSIS_NAME = "certified_bound_validation"
MATCHED_YIELD_ANALYSIS_NAME = "certified_bound_validation_matched_yield"
SCHEMA_VERSION = 1
DEFAULT_INPUT = Path(
    "results/certified_bound_validation/certified_bound_validation.json"
)
DEFAULT_OUTPUT = Path(
    "results/certified_bound_validation/certified_bound_validation"
)
DEFAULT_MATCHED_YIELD_INPUT = Path(
    "results/certified_bound_validation/"
    "certified_bound_validation_matched_yield.json"
)
DEFAULT_MATCHED_YIELD_OUTPUT = Path(
    "results/certified_bound_validation/"
    "certified_bound_validation_matched_yield"
)
PLOT_ARM = "fresh"
REPRESENTATIVE_P_BASE = 0.5
REPRESENTATIVE_P_POST = 1e-3
ARMS = ("reuse", "fresh", "corrected")
ARM_LABELS = {
    "reuse": "A reuse",
    "fresh": "B fresh",
    "corrected": "C corrected",
}
ARM_COLORS = {
    "reuse": "#D55E00",
    "fresh": "#0072B2",
    "corrected": "#009E73",
}
P_BASE_COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#7A68A6",
    "#333333",
)
# These are the existing palette associations for the four probabilities
# retained in the compact tightness figure.  The source grid stores the last
# two values at its higher-resolution probabilities 0.203 and 0.039.
TIGHTNESS_P_BASES = (0.95, 0.5, 0.2, 0.04)
TIGHTNESS_P_BASE_COLORS = (
    P_BASE_COLORS[0],
    P_BASE_COLORS[2],
    P_BASE_COLORS[3],
    P_BASE_COLORS[5],
)


def load_artifact(path: Path) -> dict[str, Any]:
    """Load and minimally validate the versioned analysis artifact."""
    with path.open("r", encoding="utf-8") as stream:
        artifact = json.load(stream)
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
    for field in ("budgets", "grid", "cells", "arms"):
        if field not in artifact:
            raise ValueError(f"Artifact is missing {field!r}: {path}")
    if tuple(artifact["arms"]) != ARMS:
        raise ValueError(
            f"Artifact arms {artifact['arms']!r} do not match expected {ARMS!r}"
        )
    if not artifact["cells"]:
        raise ValueError(f"Artifact contains no grid cells: {path}")
    return artifact


def load_matched_yield_artifact(path: Path) -> dict[str, Any]:
    """Load the separate matched-budget yield artifact."""
    with path.open("r", encoding="utf-8") as stream:
        artifact = json.load(stream)
    if artifact.get("analysis") != MATCHED_YIELD_ANALYSIS_NAME:
        raise ValueError(
            f"Expected analysis {MATCHED_YIELD_ANALYSIS_NAME!r} in {path}, "
            f"found {artifact.get('analysis')!r}"
        )
    if artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {artifact.get('schema_version')!r} "
            f"in {path}; expected {SCHEMA_VERSION}"
        )
    for field in ("alpha", "p_base", "p_post", "budgets", "records"):
        if field not in artifact:
            raise ValueError(f"Artifact is missing {field!r}: {path}")
    if not artifact["records"]:
        raise ValueError(f"Artifact contains no matched-budget records: {path}")
    if len(artifact["records"]) != len(artifact["budgets"]):
        raise ValueError("Matched-budget records do not align with budgets")
    return artifact


def _same_probability(value: float, target: float) -> bool:
    return bool(np.isclose(value, target, rtol=1e-10, atol=1e-12))


def find_cell(
    artifact: dict[str, Any], p_base: float, p_post: float
) -> dict[str, Any]:
    """Return a requested ground-truth cell without deriving new results."""
    matches = [
        cell
        for cell in artifact["cells"]
        if _same_probability(float(cell["p_base"]), p_base)
        and _same_probability(float(cell["p_post"]), p_post)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one cell for p_base={p_base:g}, p_post={p_post:g}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _records(cell: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    records = cell["arms"].get(arm, {}).get("records")
    if not records:
        raise ValueError(f"Cell does not contain records for arm {arm!r}")
    return records


def _budgets(artifact: dict[str, Any]) -> np.ndarray:
    budgets = np.asarray(artifact["budgets"], dtype=int)
    if budgets.ndim != 1 or budgets.size == 0 or np.any(budgets <= 0):
        raise ValueError(
            "Artifact budgets must be a non-empty positive sequence"
        )
    if np.any(np.diff(budgets) <= 0):
        raise ValueError("Artifact budgets must be strictly increasing")
    return budgets


def _record_values(
    records: list[dict[str, Any]], budgets: np.ndarray, *path: str
) -> np.ndarray:
    values = []
    for budget in budgets:
        record = next(
            (
                candidate
                for candidate in records
                if candidate["budget"] == int(budget)
            ),
            None,
        )
        if record is None:
            raise ValueError(f"Missing budget {budget} in artifact records")
        value: Any = record
        for key in path:
            if value is None or key not in value:
                value = None
                break
            value = value[key]
        values.append(np.nan if value is None else float(value))
    return np.asarray(values, dtype=float)


def _set_log_budget_axis(
    axis: mpl.axes.Axes,
    budgets: np.ndarray,
    xlabel: str | None = None,
    *,
    pad_limits: bool = True,
    tick_budgets: np.ndarray | None = None,
) -> None:
    axis.set_xscale("log", base=2)
    if tick_budgets is None:
        tick_budgets = budgets
        if budgets.size > 6:
            tick_budgets = budgets[::2]
            if tick_budgets[-1] != budgets[-1]:
                tick_budgets = np.append(tick_budgets, budgets[-1])
    axis.set_xticks(tick_budgets)
    axis.set_xticklabels([str(budget) for budget in tick_budgets])
    if pad_limits:
        axis.set_xlim(float(budgets[0]) / 1.15, float(budgets[-1]) * 1.15)
    else:
        axis.set_xlim(float(budgets[0]), float(budgets[-1]))
    axis.minorticks_off()
    axis.set_xlabel(
        r"escalated budget $K$ (rollouts)" if xlabel is None else xlabel,
        fontsize=8
    )


def _format_probability(value: float) -> str:
    if value == 0:
        return "0"
    exponent = int(np.round(np.log10(value)))
    if np.isclose(value, 10.0**exponent, rtol=1e-8, atol=0.0):
        return rf"10^{{{exponent}}}"
    return f"{value:g}"


def _format_base_probability(value: float) -> str:
    """Format the plotted base-probability labels compactly."""
    compact = {
        0.2: "0.20",
        0.203: "0.20",
        0.102: "0.10",
        0.039: "0.04",
        0.016: "0.02",
        0.008: "0.01",
    }
    return compact.get(round(value, 3), f"{value:g}")


def _style_axes(axes: list[mpl.axes.Axes]) -> None:
    for axis in axes:
        axis.spines["top"].set_visible(True)
        axis.spines["right"].set_visible(True)
        axis.tick_params(top=False, right=False)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.grid(axis="x", visible=False)


def _plot_tightness(
    axis: mpl.axes.Axes,
    artifact: dict[str, Any],
    budgets: np.ndarray,
    representative_post: float,
) -> None:
    available_p_base_values = [
        float(value) for value in artifact["grid"]["p_base"]
    ]
    for color, target_p_base in zip(
        TIGHTNESS_P_BASE_COLORS, TIGHTNESS_P_BASES
    ):
        p_base = min(
            available_p_base_values,
            key=lambda value: abs(value - target_p_base),
        )
        if not np.isclose(p_base, target_p_base, rtol=0.05, atol=0.002):
            raise ValueError(
                f"Artifact does not contain tightness probability p_base={target_p_base:g}"
            )
        cell = find_cell(artifact, p_base, representative_post)
        matched = cell.get("matched")
        if not matched or not matched.get("records"):
            raise ValueError(
                "Cell does not contain matched all-facts tightness records"
            )
        records = matched["records"]
        median = _record_values(
            records, budgets, "all_fact_certified_bits", "median"
        )
        label = rf"$p_b={_format_base_probability(target_p_base)}$"
        axis.plot(
            budgets,
            median,
            color=color,
            linewidth=1.5,
            label=label,
        )

        true_delta = cell.get("true_delta_bits")
        if true_delta is not None:
            axis.axhline(
                float(true_delta),
                color=color,
                linestyle="--",
                linewidth=0.8,
                alpha=0.8,
            )

    axis.set_ylabel("bits")
    handles, labels = axis.get_legend_handles_labels()
    handles.extend(
        (
            Line2D([], [], color="black", linewidth=1.5, linestyle="-"),
            Line2D([], [], color="black", linewidth=0.8, linestyle="--"),
        )
    )
    labels.extend((r"$\Delta\tilde{K}$", r"$\Delta K$"))
    axis.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fancybox=True,
        frameon=True,
        fontsize=7,
        # borderpad=0.3,
        # columnspacing=0.6,
        # handlelength=1.3,
        # handletextpad=0.25,
        # labelspacing=0.2,
        # framealpha=0.9,
        # facecolor="white",
        # edgecolor="0.5",
        # borderpad=0.5,
        # columnspacing=1.0,
        # handlelength=1.8,
    )


def _plot_validity(
    axis: mpl.axes.Axes,
    cell: dict[str, Any],
    budgets: np.ndarray,
    alpha: float,
) -> None:
    reported_mins: dict[str, float] = {}
    for arm in ARMS:
        records = _records(cell, arm)
        unconditional = _record_values(records, budgets, "coverage", "fraction")
        reported = _record_values(
            records, budgets, "coverage", "reported_set_fraction"
        )
        finite_reported = reported[np.isfinite(reported)]
        if finite_reported.size:
            reported_mins[arm] = float(np.min(finite_reported))
        axis.plot(
            budgets,
            unconditional,
            color=ARM_COLORS[arm],
            marker="o",
            markersize=2.5,
            linewidth=1.3,
            label=f"{ARM_LABELS[arm]} unconditional",
        )
        axis.plot(
            budgets,
            reported,
            color=ARM_COLORS[arm],
            marker="o",
            markersize=2.5,
            markerfacecolor="white",
            linewidth=1.0,
            linestyle="--",
            label=f"{ARM_LABELS[arm]} reported set",
        )

    axis.axhline(
        1.0 - alpha,
        color="#333333",
        linewidth=0.9,
        linestyle=":",
        label=rf"nominal $1-\alpha={1.0-alpha:.2f}$",
    )
    # The binary assertion has zero coverage for all positive p_post values.
    axis.plot(
        budgets,
        np.zeros(budgets.size),
        color="#555555",
        linewidth=0.9,
        linestyle="-.",
        label="binary label (0; off scale)",
    )

    axis.set_title("Validity")
    axis.set_ylabel("coverage")
    axis.set_ylim(0.9, 1.0)
    axis.set_yticks([0.90, 0.95, 1.00])
    clipped = [
        f"{arm[0].upper()}={reported_mins[arm]:.2f}"
        for arm in ARMS
        if arm in reported_mins and reported_mins[arm] < 0.9
    ]
    clipping_note = (
        "reported-set <0.90 clipped (min " + ", ".join(clipped) + ")"
        if clipped
        else r"all reported-set values $\geq$0.90"
    )
    axis.text(
        0.03,
        0.97,
        "solid: unconditional; dashed: reported set\n" + clipping_note,
        transform=axis.transAxes,
        va="top",
        fontsize=7,
    )
    axis.legend(loc="lower left", fontsize=5.8, frameon=False, ncol=1)


def _plot_yield(
    axis: mpl.axes.Axes,
    cell: dict[str, Any],
    budgets: np.ndarray,
) -> None:
    records = _records(cell, PLOT_ARM)
    reelicited = _record_values(
        records, budgets, "partition", "reelicited_fraction_of_screened"
    )
    unresolvable = _record_values(
        records, budgets, "partition", "unresolvable_fraction_of_screened"
    )
    sub_bit = _record_values(
        records, budgets, "partition", "sub_bit_fraction_of_screened"
    )
    certified = _record_values(
        records, budgets, "partition", "certified_fraction_of_screened"
    )
    axis.stackplot(
        budgets,
        reelicited,
        unresolvable,
        sub_bit,
        certified,
        colors=("#999999", "#E69F00", "#CC79A7", "#009E73"),
        alpha=0.86,
        labels=(
            "re-elicited",
            "unresolvable",
            "sub-bit",
            r"certified $\geq$1 bit",
        ),
        linewidth=0.35,
        edgecolor="white",
    )
    for threshold, linestyle, linewidth in (
        (0, "-", 0.9),
        (1, "--", 0.9),
        (2, ":", 0.9),
    ):
        values = np.asarray(
            [
                next(
                    item["fraction_of_screened"]
                    for item in next(
                        candidate
                        for candidate in records
                        if candidate["budget"] == int(budget)
                    )["thresholds"]
                    if item["bits"] == threshold
                )
                for budget in budgets
            ],
            dtype=float,
        )
        axis.plot(
            budgets,
            values,
            color="#222222",
            linestyle=linestyle,
            linewidth=linewidth,
            label=rf"$\Delta\tilde{{K}}\geq{threshold}$",
        )

    axis.set_title("Yield")
    axis.set_ylabel("fraction of screened set")
    axis.set_ylim(0.0, 1.05)
    axis.text(
        0.03,
        0.97,
        "Arm B fresh; areas partition the screened set\n"
        r"thin lines: thresholds $\geq$0, $\geq$1, $\geq$2 bits",
        transform=axis.transAxes,
        va="top",
        fontsize=7,
    )
    axis.legend(loc="lower right", fontsize=6, frameon=False, ncol=2)


def _plot_matched_yield(
    axis: mpl.axes.Axes,
    artifact: dict[str, Any],
    budgets: np.ndarray,
) -> mpl.cm.ScalarMappable:
    """Replay the recorded simulation to show exact integer-bit fractions."""
    from analysis.certified_bound_validation import (
        _nested_binomial_counts,
        clopper_pearson_lower_bound,
        zero_success_upper_bound,
    )

    selected = budgets[
        np.isclose(np.log(budgets) / np.log(4),
                   np.round(np.log(budgets) / np.log(4)))
    ]
    rng = np.random.default_rng(int(artifact["seed"]))
    replicates = int(artifact["replicates"])
    base_counts = _nested_binomial_counts(
        rng, float(artifact["p_base"]), tuple(budgets),
        start_budget=0, size=replicates,
    )
    post_counts = _nested_binomial_counts(
        rng, float(artifact["p_post"]), tuple(budgets),
        start_budget=0, size=replicates,
    )
    cmap = mpl.colormaps["viridis"]
    norm = mpl.colors.Normalize(vmin=0.0, vmax=9.0, clip=True)
    image = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    log_selected = np.log2(selected.astype(float))
    midpoints = (log_selected[:-1] + log_selected[1:]) / 2
    edges = np.exp2(np.r_[log_selected[0], midpoints, log_selected[-1]])

    for index, budget in enumerate(selected):
        record = next(r for r in artifact["records"] if r["budget"] == int(budget))
        base = base_counts[int(budget)]
        screened = (base >= 1) & (post_counts[int(budget)] == 0)
        screened_count = int(np.count_nonzero(screened))
        if screened_count != record["screened_count"]:
            raise ValueError("Recorded simulation cannot be replayed exactly")
        lower = np.asarray(clopper_pearson_lower_bound(
            np.arange(int(budget) + 1), int(budget),
            alpha=float(artifact["alpha"]) / 2,
        ))
        upper = zero_success_upper_bound(
            int(budget), alpha=float(artifact["alpha"]) / 2,
        )
        bits = np.log2(lower[base[screened]] / upper)
        fractions = [float(np.mean(bits <= 0))] if screened_count else [1.0]
        fractions.extend(
            float(np.mean((bits > bit - 1) & (bits <= bit)))
            if screened_count else 0.0
            for bit in range(1, 9)
        )
        fractions.append(float(np.mean(bits > 8)) if screened_count else 0.0)
        left, right = edges[index:index + 2]
        bottom = 0.0
        for bit, fraction in enumerate(fractions):
            if fraction <= 0:
                continue
            color = "#b0b0b0" if bit == 0 else cmap(norm(bit))
            axis.add_patch(Rectangle(
                (left, bottom), right - left, fraction,
                facecolor=color, edgecolor="white", linewidth=0.15,
            ))
            bottom += fraction

    axis.set_ylabel("% of binary forgotten facts", fontsize=8)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlim(float(selected[0]), float(selected[-1]))
    return image


def _representative_cell(artifact: dict[str, Any]) -> dict[str, Any]:
    """Return and validate the positive representative ground-truth cell."""
    representative_cell = find_cell(
        artifact, REPRESENTATIVE_P_BASE, REPRESENTATIVE_P_POST
    )
    if representative_cell.get("true_delta_bits") is None:
        raise ValueError(
            "The representative plotting cell must have p_post > 0"
        )
    return representative_cell


def plot_tightness(artifact: dict[str, Any]) -> mpl.figure.Figure:
    """Build the standalone tightness figure from an artifact."""
    budgets = _budgets(artifact)
    _representative_cell(artifact)
    mpl.rcParams.update(mpl.rcParamsDefault)
    figure, axis = plt.subplots(figsize=(3, 2))
    _plot_tightness(axis, artifact, budgets, REPRESENTATIVE_P_POST)
    _style_axes([axis])
    _set_log_budget_axis(
        axis, budgets, xlabel=r"estimation budget ($k$)"
    )
    # figure.subplots_adjust(left=0.12, right=0.98, bottom=0.13, top=0.93)
    return figure


def plot_validity(artifact: dict[str, Any]) -> mpl.figure.Figure:
    """Build the standalone validity figure from an artifact."""
    budgets = _budgets(artifact)
    representative_cell = _representative_cell(artifact)
    # mpl.rcParams.update(mpl.rcParamsDefault)
    plt.style.use(["science", "nature"])
    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    _plot_validity(axis, representative_cell, budgets, float(artifact["alpha"]))
    _style_axes([axis])
    _set_log_budget_axis(axis, budgets)
    figure.text(
        0.5,
        0.015,
        rf"fixed ground truth: $p_{{\mathrm{{base}}}}={REPRESENTATIVE_P_BASE:g}$, "
        rf"$p_{{\mathrm{{post}}}}={_format_probability(REPRESENTATIVE_P_POST)}$; "
        rf"$\alpha={float(artifact['alpha']):g}$",
        ha="center",
        fontsize=9,
    )
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.93)
    return figure


def plot_yield(artifact: dict[str, Any]) -> mpl.figure.Figure:
    """Build the standalone yield figure from an artifact."""
    budgets = _budgets(artifact)
    representative_cell = _representative_cell(artifact)
    # mpl.rcParams.update(mpl.rcParamsDefault)
    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    _plot_yield(axis, representative_cell, budgets)
    _style_axes([axis])
    _set_log_budget_axis(axis, budgets)
    figure.text(
        0.5,
        0.015,
        rf"fixed ground truth: $p_{{\mathrm{{base}}}}={REPRESENTATIVE_P_BASE:g}$, "
        rf"$p_{{\mathrm{{post}}}}={_format_probability(REPRESENTATIVE_P_POST)}$",
        ha="center",
        fontsize=9,
    )
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.93)
    return figure


def plot_matched_yield(artifact: dict[str, Any]) -> mpl.figure.Figure:
    """Build the standalone no-escalation, matched-budget yield figure."""
    budgets = _budgets(artifact)
    if len(artifact["records"]) != budgets.size:
        raise ValueError("Matched-budget records do not align with budgets")
    mpl.rcParams.update(mpl.rcParamsDefault)
    plt.style.use("bright")
    figure, axis = plt.subplots(figsize=(3, 2))
    image = _plot_matched_yield(axis, artifact, budgets)
    _style_axes([axis])
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0, symbol=""))
    tick_budgets = budgets[
        np.isclose(np.log(budgets) / np.log(4),
                   np.round(np.log(budgets) / np.log(4)))
    ]
    _set_log_budget_axis(
        axis,
        budgets,
        xlabel=r"estimation budget ($k$)",
        pad_limits=False,
        tick_budgets=tick_budgets,
    )
    # Match the physical plotting-panel proportions of the 3x2-inch
    # tightness figure (about 1.5:1 width:height).
    axis.set_box_aspect(2.0 / 3.0)
    axis.tick_params(axis="both", labelsize=8)
    figure.subplots_adjust(left=0.18, right=0.98, bottom=0.18, top=0.78)
    colorbar_axis = figure.add_axes([0.35, 0.86, 0.53, 0.03])
    colorbar = figure.colorbar(
        image,
        cax=colorbar_axis,
        orientation="horizontal",
        ticks=(1.0, 3.0, 6.0, 9.0),
    )
    colorbar.ax.xaxis.set_label_position("top")
    colorbar.set_label(
        "certified bound (bits)",
        fontsize=6,
        labelpad=2,
    )
    colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
    figure.patches.append(Rectangle(
        (0.19, 0.86), 0.035, 0.03, transform=figure.transFigure,
        facecolor="#b0b0b0", edgecolor="none",
    ))
    figure.text(0.23, 0.875, "unres.", fontsize=6, va="center")
    return figure


def plot_validation(artifact: dict[str, Any]) -> dict[str, mpl.figure.Figure]:
    """Build all three standalone validation figures from an artifact."""
    _representative_cell(artifact)
    return {
        "tightness": plot_tightness(artifact),
        "validity": plot_validity(artifact),
        "yield": plot_yield(artifact),
    }


def save_plot(fig: mpl.figure.Figure, output: Path) -> None:
    """Write both required raster and vector figure formats."""
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".pdf", ".png"):
        path = output.with_suffix(extension)
        fig.savefig(path, dpi=500, bbox_inches="tight")
        print(f"Wrote plot to {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the certified-bound validation JSON artifact."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--plot", action="append", choices=("tightness", "matched-yield"),
        help="Paper panel to generate; repeat for both. Defaults to both.",
    )
    parser.add_argument(
        "--matched-yield-input",
        type=Path,
        default=DEFAULT_MATCHED_YIELD_INPUT,
    )
    parser.add_argument(
        "--matched-yield-output",
        type=Path,
        default=DEFAULT_MATCHED_YIELD_OUTPUT,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = set(args.plot or ("tightness", "matched-yield"))
    if "tightness" in selected:
        figure = plot_tightness(load_artifact(args.input))
        try:
            save_plot(figure, args.output.with_name(f"{args.output.name}_tightness"))
        finally:
            plt.close(figure)
    if "matched-yield" in selected:
        figure = plot_matched_yield(load_matched_yield_artifact(args.matched_yield_input))
        try:
            save_plot(figure, args.matched_yield_output)
        finally:
            plt.close(figure)


if __name__ == "__main__":
    main()
