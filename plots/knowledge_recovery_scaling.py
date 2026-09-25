"""Plot knowledge-recovery scaling analysis artifacts."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots


DEFAULT_ANALYSIS = Path(
    "results/knowledge_recovery_scaling/knowledge_recovery_scaling.json"
)
DEFAULT_OUTPUT = Path(
    "results/knowledge_recovery_scaling/knowledge_recovery_scaling"
)
MODEL_ORDER = ("olmo_3_7b", "smollm3_3b", "qwen3_5_35b_a3b")
DATASET_ORDER = ("entity_questions", "simpleqa_verified", "ikp")
ANALYSIS_VERSION = 7

MODEL_COLORS = {
    "olmo_3_7b": "#4477AA",
    "smollm3_3b": "#EE6677",
    "qwen3_5_35b_a3b": "#228833",
}

CERTIFIED_BUDGETS = (128, 256, 512, 1024)
CERTIFIED_BITS = (0, 1, 2, 3)
CERTIFIED_COMPARISONS = {0: ">", 1: ">=", 2: ">=", 3: ">="}
CERTIFIED_DATASET_LABELS = {
    "entity_questions": "EntityQuestions",
    "simpleqa_verified": "SimpleQA Verified",
    "ikp": "Incompressible Knowledge Probes",
}
CERTIFIED_MODEL_LABELS = {
    "olmo_3_7b": "Olmo-3-7B",
    "smollm3_3b": "SmolLM3-3B",
    "qwen3_5_35b_a3b": "Qwen3.5-35B-A3B",
}
CERTIFIED_MARKERS = ("o", "s", "^", "D")
ALL_FACTS_CERTIFIED_BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
CERTIFIED_POOLED_X_TICKS = (1, 4, 16, 64, 256, 1024)


def load_analysis(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected analysis schema in {path}")
    if payload.get("analysis") != "knowledge_recovery_scaling":
        raise ValueError(f"Unexpected analysis schema in {path}")
    if (
        payload.get("version") != ANALYSIS_VERSION
        or not isinstance(payload.get("groups"), list)
    ):
        raise ValueError(f"Unsupported recovery-scaling artifact in {path}")
    return payload


def _style() -> None:
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    })


def _group_lookup(payload: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    groups = {
        (group["model_key"], group["dataset_key"]): group
        for group in payload["groups"]
    }
    expected = {(model, dataset) for model in MODEL_ORDER for dataset in DATASET_ORDER}
    if set(groups) != expected:
        raise ValueError(
            "Analysis artifact does not contain the expected model/dataset groups"
        )
    return groups


def _axes() -> tuple[plt.Figure, np.ndarray]:
    return plt.subplots(
        len(MODEL_ORDER),
        len(DATASET_ORDER),
        figsize=(10.2, 2.7 * len(MODEL_ORDER)),
        sharex=False,
        sharey=False,
    )


def save_plot(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight", dpi=240)
    plt.close(fig)


def plot_curves(payload: dict[str, Any], output: Path) -> None:
    """Plot exact empirical and fitted pass@k curves by endpoint."""
    _style()
    groups = _group_lookup(payload)
    fig, axes = _axes()
    budgets = np.asarray(payload["budgets"])
    fit_cutoff = max(payload["fit_cutoffs"])
    for row, model_key in enumerate(MODEL_ORDER):
        for column, dataset_key in enumerate(DATASET_ORDER):
            ax = axes[row, column]
            group = groups[(model_key, dataset_key)]
            colors = plt.cm.viridis(np.linspace(0.08, 0.92, group["checkpoints"]))
            for checkpoint_index, (checkpoint, color) in enumerate(
                zip(group["checkpoint_results"], colors)
            ):
                empirical = [record["pass_at_k"] for record in checkpoint["empirical"]]
                holdout = next(
                    fit for fit in checkpoint["budget_holdout_fits"]
                    if fit["fit_cutoff"] == fit_cutoff
                )
                fitted = [record["pass_at_k"] for record in holdout["curve"]]
                label = checkpoint["label"] if checkpoint_index in (0, group["checkpoints"] - 1) else None
                ax.plot(budgets, fitted, color=color, linewidth=0.8, alpha=0.75)
                ax.scatter(
                    budgets, empirical, color=color, s=7, marker="o", linewidths=0,
                    label=label, zorder=3,
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks(budgets, [str(value) for value in budgets])
            ax.grid(alpha=0.22, linewidth=0.5)
            ax.set_title(f"{group['model']} · {group['dataset']}")
            ax.set_xlabel("Rollout budget $k$")
            if column == 0:
                ax.set_ylabel("pass@$k$")
            ax.legend(title="First / last", frameon=False, loc="lower right")
    fig.suptitle(
        "Fact extractability as the rollout budget increases\n"
        f"(points: exact empirical; lines: model fit through $k={fit_cutoff}$)"
    )
    fig.tight_layout()
    save_plot(fig, output.with_name(f"{output.name}_curves"))


def plot_asymptotes(payload: dict[str, Any], output: Path) -> None:
    """Plot observed pass@max budget against fitted recoverable asymptotes."""
    _style()
    groups = _group_lookup(payload)
    fig, axes = _axes()
    largest_budget = max(payload["budgets"])
    for row, model_key in enumerate(MODEL_ORDER):
        for column, dataset_key in enumerate(DATASET_ORDER):
            ax = axes[row, column]
            group = groups[(model_key, dataset_key)]
            x = np.arange(group["checkpoints"])
            observed = np.asarray([
                next(
                    record["pass_at_k"]
                    for record in checkpoint["empirical"]
                    if record["budget"] == largest_budget
                )
                for checkpoint in group["checkpoint_results"]
            ])
            asymptote = np.asarray([
                checkpoint["full_fit"]["asymptote"]
                for checkpoint in group["checkpoint_results"]
            ])
            ci = np.asarray([
                checkpoint["full_fit"]["asymptote_ci95"]
                for checkpoint in group["checkpoint_results"]
            ], dtype=float)
            ax.plot(
                x,
                observed,
                color="#2166ac",
                marker="o",
                markersize=2.5,
                label=f"Observed pass@{largest_budget}",
            )
            ax.plot(
                x, asymptote, color="#b2182b", marker="s", markersize=2.3,
                label="Fitted asymptote (boundary)",
            )
            ax.fill_between(x, ci[:, 0], ci[:, 1], color="#b2182b", alpha=0.14, linewidth=0)
            ax.fill_between(x, observed, asymptote, color="#b2182b", alpha=0.08, linewidth=0)
            labels = group["checkpoint_labels"]
            tick_indices = sorted(set((0, len(labels) // 2, len(labels) - 1)))
            ax.set_xticks(tick_indices, [labels[index] for index in tick_indices], rotation=20, ha="right")
            ax.grid(axis="y", alpha=0.22, linewidth=0.5)
            ax.set_title(f"{group['model']} · {group['dataset']}")
            ax.set_xlabel("Checkpoint")
            if column == 0:
                ax.set_ylabel("Fraction of facts")
            ax.legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Asymptote identifiability diagnostic\n"
        f"(observed pass@{largest_budget}; red: fitted asymptote and 95% CI)"
    )
    fig.tight_layout()
    save_plot(fig, output.with_name(f"{output.name}_asymptotes"))


def _annotated_heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    xlabels: list[str],
    ylabels: list[str],
    *,
    cmap: str,
    vmin: float,
    vmax: float,
    formatter: Any,
) -> Any:
    masked = np.ma.masked_invalid(values)
    image = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(xlabels)), xlabels)
    ax.set_yticks(np.arange(len(ylabels)), ylabels)
    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            if np.isfinite(values[y, x]):
                ax.text(x, y, formatter(values[y, x]), ha="center", va="center", fontsize=6)
    return image


def plot_validation(payload: dict[str, Any], output: Path) -> None:
    """Plot model MAE improvement over a flat last-observation baseline."""
    _style()
    groups = _group_lookup(payload)
    cutoffs = payload["fit_cutoffs"]
    budgets = payload["budgets"]
    fig, axes = _axes()
    extrema = []
    matrices = {}
    for key, group in groups.items():
        matrix = np.full((len(cutoffs), len(budgets)), np.nan)
        for cutoff_index, cutoff in enumerate(cutoffs):
            for target_index, target in enumerate(budgets):
                records = [
                    record
                    for checkpoint in group["checkpoint_results"]
                    for record in checkpoint["validation"]
                    if record["fit_cutoff"] == cutoff and record["target_budget"] == target
                ]
                if records:
                    model_mae = np.mean([record["absolute_error"] for record in records])
                    flat_mae = np.mean([record["flat_absolute_error"] for record in records])
                    matrix[cutoff_index, target_index] = 100.0 * (model_mae - flat_mae)
        matrices[key] = matrix
        extrema.extend(np.abs(matrix[np.isfinite(matrix)]))
    limit = max(extrema) if extrema else 0.01
    image = None
    for row, model_key in enumerate(MODEL_ORDER):
        for column, dataset_key in enumerate(DATASET_ORDER):
            ax = axes[row, column]
            group = groups[(model_key, dataset_key)]
            image = _annotated_heatmap(
                ax,
                matrices[(model_key, dataset_key)],
                [str(value) for value in budgets],
                [str(value) for value in cutoffs],
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                formatter=lambda value: f"{value:+.1f}",
            )
            ax.set_title(f"{group['model']} · {group['dataset']}")
            ax.set_xlabel("Predicted budget")
            if column == 0:
                ax.set_ylabel("Fit cutoff")
    assert image is not None
    fig.subplots_adjust(left=0.07, right=0.86, bottom=0.1, top=0.88, wspace=0.38, hspace=0.4)
    colorbar_axis = fig.add_axes((0.89, 0.2, 0.018, 0.62))
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Model MAE − flat MAE (percentage points)")
    fig.suptitle("Budget-holdout validation (blue is better than flat)")
    save_plot(fig, output.with_name(f"{output.name}_validation"))


def plot_forgetting_recovery(payload: dict[str, Any], output: Path) -> None:
    """Plot recovery of apparent base-to-final forgetting."""
    _style()
    groups = _group_lookup(payload)
    budgets = payload["budgets"]
    fig, axes = _axes()
    image = None
    for row, model_key in enumerate(MODEL_ORDER):
        for column, dataset_key in enumerate(DATASET_ORDER):
            ax = axes[row, column]
            group = groups[(model_key, dataset_key)]
            lookup = {
                (record["baseline_budget"], record["target_budget"]): record
                for record in group["aggregate_forgetting_recovery"]
            }
            matrix = np.full((len(budgets), len(budgets)), np.nan)
            for baseline_index, baseline in enumerate(budgets):
                for target_index, target in enumerate(budgets):
                    if target >= baseline:
                        matrix[baseline_index, target_index] = lookup[(baseline, target)]["recovered_fraction"]
            image = _annotated_heatmap(
                ax,
                matrix,
                [str(value) for value in budgets],
                [str(value) for value in budgets],
                cmap="YlGnBu",
                vmin=0.0,
                vmax=1.0,
                formatter=lambda value: f"{100 * value:.0f}",
            )
            ax.set_title(f"{group['model']} · {group['dataset']}")
            ax.set_xlabel("Expanded budget $K$")
            if column == 0:
                ax.set_ylabel("Initial budget $b$")
    assert image is not None
    fig.subplots_adjust(left=0.07, right=0.86, bottom=0.1, top=0.88, wspace=0.38, hspace=0.4)
    colorbar_axis = fig.add_axes((0.89, 0.2, 0.018, 0.62))
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Apparent forgetting recovered")
    fig.suptitle("Recovery of base-to-final apparent forgetting with nested sampling")
    save_plot(fig, output.with_name(f"{output.name}_forgetting_recovery"))


def plot_fixed_baseline_recovery(payload: dict[str, Any], output: Path) -> None:
    """Plot recovery after an initial 128-rollout forgetting assessment."""
    _style()
    groups = _group_lookup(payload)
    target_budgets = (128, 256, 512, 1024)
    colors = {
        "entity_questions": "#3b4cc0",
        "simpleqa_verified": "#2a9d8f",
        "ikp": "#e76f51",
    }
    markers = {
        "entity_questions": "o",
        "simpleqa_verified": "s",
        "ikp": "^",
    }
    fig, axes = plt.subplots(1, len(MODEL_ORDER), figsize=(7.1, 2.25), sharey=True)
    for ax, model_key in zip(axes, MODEL_ORDER):
        for dataset_key in DATASET_ORDER:
            group = groups[(model_key, dataset_key)]
            records = {
                record["target_budget"]: record
                for record in group["aggregate_forgetting_recovery"]
                if record["baseline_budget"] == 128
            }
            values = np.asarray([
                records[budget]["recovered_fraction"] for budget in target_budgets
            ])
            intervals = np.asarray([
                records[budget]["recovered_fraction_ci95"] for budget in target_budgets
            ])
            errors = np.vstack((values - intervals[:, 0], intervals[:, 1] - values))
            ax.errorbar(
                target_budgets,
                100.0 * values,
                yerr=100.0 * errors,
                color=colors[dataset_key],
                marker=markers[dataset_key],
                markersize=3.5,
                linewidth=1.2,
                capsize=2,
                label=group["dataset"],
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(target_budgets, [str(value) for value in target_budgets])
        ax.set_ylim(-3, 100)
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.set_title(groups[(model_key, DATASET_ORDER[0])]["model"])
        ax.set_xlabel("Final-checkpoint budget $K$")
    axes[0].set_ylabel("128-rollout forgetting recovered (%)")
    axes[-1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save_plot(fig, output.with_name(f"{output.name}_fixed_128_recovery"))


def _multiplier_recovery_summary(
    group: dict[str, Any], budgets: list[int]
) -> list[dict[str, float | int]]:
    """Average apparent-forgetting recovery over baselines at each multiplier."""
    eligible_budgets = set(budgets)
    values_by_multiplier: dict[Fraction, list[float]] = {}
    for record in group["aggregate_forgetting_recovery"]:
        baseline = record["baseline_budget"]
        target = record["target_budget"]
        if baseline not in eligible_budgets or target not in eligible_budgets or target < baseline:
            continue
        multiplier = Fraction(target, baseline)
        values_by_multiplier.setdefault(multiplier, []).append(
            float(record["recovered_fraction"])
        )
    summaries = []
    for multiplier, values in sorted(values_by_multiplier.items()):
        observations = np.asarray(values, dtype=float)
        summaries.append({
            "multiplier": float(multiplier),
            "mean": float(np.mean(observations)),
            "std": float(np.std(observations, ddof=0)),
            "baselines": len(values),
        })
    return summaries


def plot_multiplier_recovery_average(payload: dict[str, Any], output: Path) -> None:
    """Plot apparent-forgetting recovery averaged by budget multiplier."""
    plt.style.use(["science", "nature", "grid", "bright"])
    groups = _group_lookup(payload)
    budgets = payload["budgets"]
    figure, axes = plt.subplots(
        1, len(DATASET_ORDER), figsize=(6.4, 2.0),
        sharex=False, sharey=False,
    )
    readable_ticks = (1, 4, 16, 64, 256, 1024)
    legend_handles = []
    legend_labels = []
    for column, dataset_key in enumerate(DATASET_ORDER):
        axis = axes[column]
        for model_key in MODEL_ORDER:
            summaries = _multiplier_recovery_summary(
                groups[(model_key, dataset_key)], budgets
            )
            multipliers = np.asarray(
                [summary["multiplier"] for summary in summaries], dtype=float
            )
            means = 100.0 * np.asarray(
                [summary["mean"] for summary in summaries], dtype=float
            )
            standard_deviations = 100.0 * np.asarray(
                [summary["std"] for summary in summaries], dtype=float
            )
            color = MODEL_COLORS[model_key]
            (line,) = axis.plot(
                multipliers, means, color=color, marker="o", markersize=2.8,
                linewidth=1.2, label=CERTIFIED_MODEL_LABELS[model_key], zorder=3,
            )
            axis.fill_between(
                multipliers, means - standard_deviations,
                means + standard_deviations, color=color, alpha=0.18,
                linewidth=0, zorder=2,
            )
            if column == 0:
                legend_handles.append(line)
                legend_labels.append(line.get_label())
        axis.set_ylabel(r"forgetting recovered [\%]")
        axis.set_xscale("log", base=2)
        log_padding = 2**0.12
        axis.set_xlim(
            multipliers[0] / log_padding,
            multipliers[-1] * log_padding,
        )
        ticks = [
            tick for tick in readable_ticks
            if multipliers[0] <= tick <= multipliers[-1]
        ]
        axis.set_xticks(ticks, [f"{tick}×" for tick in ticks])
        axis.set_ylim(-3.0, 103.0)
        axis.set_title(CERTIFIED_DATASET_LABELS[dataset_key])
        axis.set_xlabel("budget multiplier $k_p/k_b$")
    # figure.supylabel("forgetting recovered [\%]")
    figure.subplots_adjust(
        left=0.12, right=0.99, bottom=0.20, top=0.75,
        wspace=0.18,
    )
    figure.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(MODEL_ORDER),
        frameon=True,
        fancybox=True,
    )
    save_plot(
        figure,
        output.with_name(f"{output.name}_forgetting_recovery_multiplier_average"),
    )


def _certified_threshold_label(bits: int, comparison: str) -> str:
    """Return the math-formatted label used for a certification threshold."""
    operator = ">" if comparison == ">" else r"\geq"
    return rf"$\Delta\tilde{{K}} {operator} {bits}$"


def _certified_group_series(
    group: dict[str, Any],
) -> tuple[int, dict[int, np.ndarray], dict[int, str]]:
    """Extract certified-forgetting fractions for one model/dataset cell.

    The analysis artifact stores the threshold definition once and the
    threshold records inside each budget record.  Keeping this normalization
    in the plotting module makes the figure independent of the order in which
    either list was serialized.
    """
    certified = group.get("certified_forgetting")
    if not isinstance(certified, dict):
        raise ValueError("Each group must contain certified_forgetting data")
    if certified.get("screen_budget") != 128:
        raise ValueError("certified_forgetting.screen_budget must be 128")
    if certified.get("available") is False:
        raise ValueError("Certified forgetting data are unavailable for this group")
    if certified.get("budgets") != list(CERTIFIED_BUDGETS):
        raise ValueError(
            "certified_forgetting.budgets must contain 128, 256, 512, and 1024"
        )
    screen_size = certified.get("screen_size")
    if (
        isinstance(screen_size, bool)
        or not isinstance(screen_size, int)
        or screen_size < 0
    ):
        raise ValueError(
            "certified_forgetting.screen_size must be a non-negative integer"
        )

    threshold_definitions = certified.get("thresholds")
    if not isinstance(threshold_definitions, list):
        raise ValueError("certified_forgetting.thresholds must be a list")
    definitions: dict[int, str] = {}
    for threshold in threshold_definitions:
        if not isinstance(threshold, dict):
            raise ValueError("Certified threshold definitions must be objects")
        bits = threshold.get("bits")
        comparison = threshold.get("comparison")
        if (
            isinstance(bits, bool)
            or not isinstance(bits, int)
            or bits not in CERTIFIED_BITS
            or bits in definitions
            or not isinstance(comparison, str)
            or comparison != CERTIFIED_COMPARISONS[bits]
        ):
            raise ValueError("Invalid certified threshold definition")
        definitions[bits] = comparison
    if set(definitions) != set(CERTIFIED_BITS):
        raise ValueError("Certified thresholds must contain bits 0, 1, 2, and 3")

    records = certified.get("records")
    if not isinstance(records, list):
        raise ValueError("certified_forgetting.records must be a list")
    record_by_budget: dict[int, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Certified budget records must be objects")
        if record.get("available") is False:
            raise ValueError("Certified forgetting data are unavailable for a budget")
        budget = record.get("budget")
        if (
            isinstance(budget, bool)
            or not isinstance(budget, int)
            or budget in record_by_budget
        ):
            raise ValueError("Certified budget records must have unique integer budgets")
        record_by_budget[budget] = record
    if set(record_by_budget) != set(CERTIFIED_BUDGETS):
        raise ValueError(
            "Certified budget records must contain budgets 128, 256, 512, and 1024"
        )

    series = {bits: [] for bits in CERTIFIED_BITS}
    for budget in CERTIFIED_BUDGETS:
        threshold_records = record_by_budget[budget].get("thresholds")
        if not isinstance(threshold_records, list):
            raise ValueError("Each certified budget record must contain thresholds")
        by_bits: dict[int, dict[str, Any]] = {}
        for threshold in threshold_records:
            if not isinstance(threshold, dict):
                raise ValueError("Certified threshold records must be objects")
            bits = threshold.get("bits")
            if (
                isinstance(bits, bool)
                or not isinstance(bits, int)
                or bits not in CERTIFIED_BITS
                or bits in by_bits
            ):
                raise ValueError("Invalid or duplicate certified threshold record")
            by_bits[bits] = threshold
        if set(by_bits) != set(CERTIFIED_BITS):
            raise ValueError("Each certified budget must contain all four thresholds")
        for bits in CERTIFIED_BITS:
            value = by_bits[bits].get("screened_fraction")
            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError("screened_fraction must be numeric") from error
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError("screened_fraction must be between 0 and 1")
            series[bits].append(value)
    return (
        screen_size,
        {bits: np.asarray(values, dtype=float) for bits, values in series.items()},
        definitions,
    )


def _certified_y_upper_limit(maximum_percentage: float) -> float:
    """Return the next strict 5pp increment plus one 5pp headroom increment."""
    if not np.isfinite(maximum_percentage) or maximum_percentage < 0.0:
        raise ValueError("maximum_percentage must be a finite non-negative value")
    # The first term is strictly above a value exactly on a 5pp boundary; the
    # second term reserves one further increment for visual headroom.
    return 5.0 * (np.floor(maximum_percentage / 5.0) + 2.0)


def plot_certified_forgetting_grid(payload: dict[str, Any], output: Path) -> None:
    """Plot fixed-screen certified forgetting across four post-training budgets."""
    plt.style.use(["science", "nature", "grid", "bright"])
    groups = _group_lookup(payload)
    bright_colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    figure, axes = plt.subplots(
        len(MODEL_ORDER),
        len(DATASET_ORDER),
        figsize=(7.0, 1.5 * len(MODEL_ORDER)),
        sharex=False,
        sharey=False,
    )

    cell_data: dict[tuple[str, str], tuple[int, dict[int, np.ndarray], dict[int, str]]] = {}
    maximum_percentage = 0.0
    for model_key in MODEL_ORDER:
        for dataset_key in DATASET_ORDER:
            screen_size, series, definitions = _certified_group_series(
                groups[(model_key, dataset_key)]
            )
            cell_data[(model_key, dataset_key)] = (screen_size, series, definitions)
            maximum_percentage = max(
                maximum_percentage,
                100.0 * float(np.max(np.concatenate(tuple(series.values())))),
            )
    y_upper = _certified_y_upper_limit(maximum_percentage)

    legend_handles = []
    legend_labels = []
    for row, model_key in enumerate(MODEL_ORDER):
        for column, dataset_key in enumerate(DATASET_ORDER):
            axis = axes[row, column]
            screen_size, series, definitions = cell_data[(model_key, dataset_key)]
            for threshold_index, bits in enumerate(CERTIFIED_BITS):
                (line,) = axis.plot(
                    CERTIFIED_BUDGETS,
                    100.0 * series[bits],
                    color=bright_colors[threshold_index % len(bright_colors)],
                    marker=CERTIFIED_MARKERS[threshold_index],
                    markersize=3.0,
                    linewidth=1.2,
                    label=_certified_threshold_label(bits, definitions[bits]),
                )
                if row == 0 and column == 0:
                    legend_handles.append(line)
                    legend_labels.append(line.get_label())
            axis.set_xscale("log", base=2)
            axis.set_xticks(
                CERTIFIED_BUDGETS,
                [str(value) for value in CERTIFIED_BUDGETS],
            )
            log_padding = 2**0.12
            axis.set_xlim(128 / log_padding, 1024 * log_padding)
            axis.set_ylim(-3.0, y_upper)
            axis.minorticks_off()
            axis.tick_params(top=False, right=False, length=0)
            axis.text(
                0.97,
                0.94,
                rf"$n=|S_{{128}}|={screen_size}$",
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=7,
            )
            axis.set_title(CERTIFIED_DATASET_LABELS[dataset_key])
            if row == len(MODEL_ORDER) - 1:
                axis.set_xlabel("post-trained budget")
            if column == 0:
                axis.set_ylabel(r"facts certified [\%]")

    figure.subplots_adjust(
        left=0.18,
        right=0.97,
        bottom=0.10,
        top=0.84,
        wspace=0.18,
        hspace=0.40,
    )
    for row, model_key in enumerate(MODEL_ORDER):
        row_axis = axes[row, 0]
        position = row_axis.get_position()
        figure.text(
            0.10,
            (position.y0 + position.y1) / 2,
            CERTIFIED_MODEL_LABELS[model_key],
            ha="center",
            va="center",
            rotation=90,
            fontsize=10,
        )

    figure.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.575, 0.985),
        ncol=4,
        frameon=True,
        fancybox=True,
    )
    save_plot(figure, output.with_name(f"{output.name}_certified_forgetting_grid"))


def _all_fact_certified_group_series(
    group: dict[str, Any],
    budgets: tuple[int, ...] = CERTIFIED_BUDGETS,
) -> tuple[int, dict[int, np.ndarray], np.ndarray, dict[int, str]]:
    """Extract matched-budget all-facts certification and binary series."""
    checked_budgets = tuple(budgets)
    summary = group.get("certified_forgetting_all_facts")
    if not isinstance(summary, dict):
        raise ValueError("Each group must contain certified_forgetting_all_facts data")
    if summary.get("available") is False:
        raise ValueError("All-facts certified forgetting data are unavailable")
    summary_budgets = summary.get("budgets")
    if (
        not isinstance(summary_budgets, list)
        or any(budget not in summary_budgets for budget in checked_budgets)
    ):
        raise ValueError(
            "certified_forgetting_all_facts.budgets must contain every requested budget"
        )
    facts = summary.get("facts")
    if isinstance(facts, bool) or not isinstance(facts, int) or facts < 1:
        raise ValueError("certified_forgetting_all_facts.facts must be positive")

    threshold_definitions = summary.get("thresholds")
    if not isinstance(threshold_definitions, list):
        raise ValueError("All-facts certified thresholds must be a list")
    definitions: dict[int, str] = {}
    for threshold in threshold_definitions:
        if not isinstance(threshold, dict):
            raise ValueError("All-facts certified threshold definitions must be objects")
        bits = threshold.get("bits")
        comparison = threshold.get("comparison")
        if (
            isinstance(bits, bool)
            or not isinstance(bits, int)
            or bits not in CERTIFIED_BITS
            or bits in definitions
            or comparison != CERTIFIED_COMPARISONS[bits]
        ):
            raise ValueError("Invalid all-facts certified threshold definition")
        definitions[bits] = comparison
    if set(definitions) != set(CERTIFIED_BITS):
        raise ValueError("All-facts certified thresholds must contain bits 0, 1, 2, and 3")

    records = summary.get("records")
    if not isinstance(records, list):
        raise ValueError("All-facts certified records must be a list")
    record_by_budget: dict[int, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("All-facts certified budget records must be objects")
        budget = record.get("budget")
        if (
            isinstance(budget, bool)
            or not isinstance(budget, int)
            or budget in record_by_budget
        ):
            raise ValueError("All-facts budget records must have unique integer budgets")
        record_by_budget[budget] = record
    if any(budget not in record_by_budget for budget in checked_budgets):
        raise ValueError(
            "All-facts certified records must contain every requested budget"
        )

    series = {bits: [] for bits in CERTIFIED_BITS}
    binary = []
    for budget in checked_budgets:
        record = record_by_budget[budget]
        threshold_records = record.get("thresholds")
        if not isinstance(threshold_records, list):
            raise ValueError("Each all-facts budget record must contain thresholds")
        by_bits = {
            threshold.get("bits"): threshold
            for threshold in threshold_records
            if isinstance(threshold, dict)
        }
        if set(by_bits) != set(CERTIFIED_BITS) or len(threshold_records) != len(CERTIFIED_BITS):
            raise ValueError("Each all-facts budget must contain all four thresholds")
        for bits in CERTIFIED_BITS:
            value = by_bits[bits].get("fraction")
            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError("All-facts threshold fractions must be numeric") from error
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError("All-facts threshold fractions must be between zero and one")
            series[bits].append(value)
        binary_record = record.get("binary_forgetting")
        if not isinstance(binary_record, dict):
            raise ValueError("Each all-facts budget must contain binary_forgetting")
        try:
            binary_value = float(binary_record.get("fraction"))
        except (TypeError, ValueError) as error:
            raise ValueError("Binary forgetting fractions must be numeric") from error
        if not np.isfinite(binary_value) or binary_value < 0.0 or binary_value > 1.0:
            raise ValueError("Binary forgetting fractions must be between zero and one")
        binary.append(binary_value)
    return (
        facts,
        {bits: np.asarray(values, dtype=float) for bits, values in series.items()},
        np.asarray(binary, dtype=float),
        definitions,
    )


def plot_certified_forgetting_all_facts_grid(
    payload: dict[str, Any], output: Path
) -> None:
    """Plot matched-budget certified loss and binary forgetting over all facts."""
    plt.style.use(["science", "nature", "grid", "bright"])
    groups = _group_lookup(payload)
    bright_colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    figure, axes = plt.subplots(
        len(MODEL_ORDER),
        len(DATASET_ORDER),
        figsize=(7.0, 1.5 * len(MODEL_ORDER)),
        sharex=False,
        sharey=False,
    )

    cell_data: dict[
        tuple[str, str],
        tuple[int, dict[int, np.ndarray], np.ndarray, dict[int, str]],
    ] = {}
    maximum_percentage = 0.0
    for model_key in MODEL_ORDER:
        for dataset_key in DATASET_ORDER:
            facts, series, binary, definitions = _all_fact_certified_group_series(
                groups[(model_key, dataset_key)]
            )
            cell_data[(model_key, dataset_key)] = (
                facts, series, binary, definitions
            )
            maximum_percentage = max(
                maximum_percentage,
                100.0 * float(np.max(np.concatenate((*series.values(), binary)))),
            )
    y_upper = _certified_y_upper_limit(maximum_percentage)

    legend_handles = []
    legend_labels = []
    for row, model_key in enumerate(MODEL_ORDER):
        for column, dataset_key in enumerate(DATASET_ORDER):
            axis = axes[row, column]
            facts, series, binary, definitions = cell_data[(model_key, dataset_key)]
            for threshold_index, bits in enumerate(CERTIFIED_BITS):
                (line,) = axis.plot(
                    CERTIFIED_BUDGETS,
                    100.0 * series[bits],
                    color=bright_colors[threshold_index % len(bright_colors)],
                    marker=CERTIFIED_MARKERS[threshold_index],
                    markersize=3.0,
                    linewidth=1.2,
                    label=_certified_threshold_label(bits, definitions[bits]),
                )
                if row == 0 and column == 0:
                    legend_handles.append(line)
                    legend_labels.append(line.get_label())
            (binary_line,) = axis.plot(
                CERTIFIED_BUDGETS,
                100.0 * binary,
                color="#222222",
                linestyle="--",
                marker="x",
                markersize=3.2,
                linewidth=1.2,
                label=r"Binary $(C_b>0, C_f=0)$",
            )
            if row == 0 and column == 0:
                legend_handles.append(binary_line)
                legend_labels.append(binary_line.get_label())
            axis.set_xscale("log", base=2)
            axis.set_xticks(
                CERTIFIED_BUDGETS,
                [str(value) for value in CERTIFIED_BUDGETS],
            )
            log_padding = 2**0.12
            axis.set_xlim(128 / log_padding, 1024 * log_padding)
            axis.set_ylim(-3.0, y_upper)
            axis.minorticks_off()
            axis.tick_params(top=False, right=False, length=0)
            axis.set_title(CERTIFIED_DATASET_LABELS[dataset_key])
            if row == len(MODEL_ORDER) - 1:
                axis.set_xlabel("rollout budget $k$")
            if column == 0:
                axis.set_ylabel(r"facts meeting criterion [\%]")

    figure.subplots_adjust(
        left=0.18,
        right=0.97,
        bottom=0.10,
        top=0.82,
        wspace=0.18,
        hspace=0.40,
    )
    for row, model_key in enumerate(MODEL_ORDER):
        position = axes[row, 0].get_position()
        figure.text(
            0.10,
            (position.y0 + position.y1) / 2,
            CERTIFIED_MODEL_LABELS[model_key],
            ha="center",
            va="center",
            rotation=90,
            fontsize=10,
        )
    figure.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.575, 0.935),
        ncol=5,
        frameon=True,
        fancybox=True,
    )
    save_plot(
        figure,
        output.with_name(f"{output.name}_certified_forgetting_all_facts_grid"),
    )


def _all_fact_certified_count_series(
    group: dict[str, Any],
) -> tuple[int, np.ndarray]:
    """Extract matched-budget counts for the ``Delta K >= 1`` criterion."""
    summary = group.get("certified_forgetting_all_facts")
    if not isinstance(summary, dict):
        raise ValueError("Each group must contain certified_forgetting_all_facts data")
    if summary.get("available") is False:
        raise ValueError("All-facts certified forgetting data are unavailable")
    if summary.get("budgets") != list(ALL_FACTS_CERTIFIED_BUDGETS):
        raise ValueError(
            "certified_forgetting_all_facts.budgets must contain budgets 1 through 1024"
        )
    facts = summary.get("facts")
    if isinstance(facts, bool) or not isinstance(facts, int) or facts < 1:
        raise ValueError("certified_forgetting_all_facts.facts must be positive")

    threshold_definitions = summary.get("thresholds")
    if not isinstance(threshold_definitions, list):
        raise ValueError("All-facts certified thresholds must be a list")
    delta_one_definitions = [
        threshold
        for threshold in threshold_definitions
        if isinstance(threshold, dict) and threshold.get("bits") == 1
    ]
    if len(delta_one_definitions) != 1 or delta_one_definitions[0].get("comparison") != ">=":
        raise ValueError("All-facts certified thresholds must define Delta K >= 1")

    records = summary.get("records")
    if not isinstance(records, list):
        raise ValueError("All-facts certified records must be a list")
    record_by_budget: dict[int, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("All-facts certified budget records must be objects")
        budget = record.get("budget")
        if (
            isinstance(budget, bool)
            or not isinstance(budget, int)
            or budget in record_by_budget
        ):
            raise ValueError("All-facts budget records must have unique integer budgets")
        record_by_budget[budget] = record
    if set(record_by_budget) != set(ALL_FACTS_CERTIFIED_BUDGETS):
        raise ValueError(
            "All-facts certified records must contain budgets 1 through 1024"
        )

    counts = []
    for budget in ALL_FACTS_CERTIFIED_BUDGETS:
        threshold_records = record_by_budget[budget].get("thresholds")
        if not isinstance(threshold_records, list):
            raise ValueError("Each all-facts budget record must contain thresholds")
        matching_thresholds = [
            threshold
            for threshold in threshold_records
            if isinstance(threshold, dict) and threshold.get("bits") == 1
        ]
        if len(matching_thresholds) != 1:
            raise ValueError(
                "Each all-facts budget must contain one Delta K >= 1 threshold"
            )
        count = matching_thresholds[0].get("count")
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= facts:
            raise ValueError("All-facts certified counts must be integers between zero and facts")
        counts.append(count)
    return facts, np.asarray(counts, dtype=float)


def plot_certified_forgetting_all_facts_pooled(
    payload: dict[str, Any], output: Path
) -> None:
    """Plot pooled counts of facts certified forgotten for each model."""
    mpl.rcParams.update(mpl.rcParamsDefault)
    groups = _group_lookup(payload)
    figure, axis = plt.subplots(1, 1, figsize=(3, 2), sharex=False, sharey=False)

    pooled_data: dict[str, np.ndarray] = {}
    for model_key in MODEL_ORDER:
        pooled_counts = np.zeros(len(ALL_FACTS_CERTIFIED_BUDGETS), dtype=float)
        for dataset_key in DATASET_ORDER:
            _, counts = _all_fact_certified_count_series(
                groups[(model_key, dataset_key)]
            )
            pooled_counts += counts
        pooled_data[model_key] = pooled_counts

    legend_handles = []
    legend_labels = []
    for model_key in MODEL_ORDER:
        counts = pooled_data[model_key]
        (line,) = axis.plot(
            ALL_FACTS_CERTIFIED_BUDGETS,
            counts,
            color=MODEL_COLORS[model_key],
            linewidth=1.5,
            label=CERTIFIED_MODEL_LABELS[model_key],
        )
        legend_handles.append(line)
        legend_labels.append(line.get_label())

    axis.set_xscale("log", base=2)
    axis.set_xticks(
        CERTIFIED_POOLED_X_TICKS,
        [str(value) for value in CERTIFIED_POOLED_X_TICKS],
    )
    axis.set_xlim(
        CERTIFIED_POOLED_X_TICKS[0] / 1.15,
        ALL_FACTS_CERTIFIED_BUDGETS[-1] * 1.15,
    )
    axis.minorticks_off()
    axis.tick_params(top=False, right=False)
    axis.spines["top"].set_visible(True)
    axis.spines["right"].set_visible(True)
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    axis.grid(axis="x", visible=False)
    axis.set_xlabel("estimation budget ($k$)")
    axis.set_ylabel(r"certified $\geq\!1$ bit lost")
    figure.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.9),
        ncol=2,
        frameon=True,
        fancybox=True,
        fontsize=7,
        # borderpad=0.3,
        # columnspacing=0.4,
        # handlelength=1.5,
        # handletextpad=0.3,
        # labelspacing=0.3,
    )
    save_plot(
        figure,
        output.with_name(f"{output.name}_certified_forgetting_all_facts_pooled"),
    )


def _certified_multiplier_series(
    group: dict[str, Any],
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Extract mean and spread of certification rates by budget multiplier."""
    summary = group.get("certified_forgetting_by_multiplier")
    if not isinstance(summary, dict):
        raise ValueError("Each group must contain multiplier certification data")
    records = summary.get("multiplier_records")
    if not isinstance(records, list) or not records:
        raise ValueError("Multiplier certification records must be a non-empty list")
    ordered = sorted(records, key=lambda record: record["multiplier"])
    multipliers = np.asarray([record["multiplier"] for record in ordered], dtype=float)
    if (
        np.any(~np.isfinite(multipliers))
        or np.any(multipliers <= 0)
        or np.any(np.diff(multipliers) <= 0)
    ):
        raise ValueError("Certified multipliers must be unique, increasing, and positive")
    means = {bits: [] for bits in CERTIFIED_BITS}
    standard_deviations = {bits: [] for bits in CERTIFIED_BITS}
    for record in ordered:
        threshold_records = record.get("thresholds")
        if not isinstance(threshold_records, list):
            raise ValueError("Each multiplier record must contain thresholds")
        by_bits = {threshold.get("bits"): threshold for threshold in threshold_records}
        if set(by_bits) != set(CERTIFIED_BITS):
            raise ValueError("Each multiplier must contain all four thresholds")
        for bits in CERTIFIED_BITS:
            mean = float(by_bits[bits].get("mean"))
            std = float(by_bits[bits].get("std"))
            if not np.isfinite(mean) or not 0.0 <= mean <= 1.0:
                raise ValueError("Certified multiplier means must be between 0 and 1")
            if not np.isfinite(std) or std < 0.0:
                raise ValueError("Certified multiplier standard deviations must be non-negative")
            means[bits].append(mean)
            standard_deviations[bits].append(std)
    return (
        multipliers,
        {bits: np.asarray(values) for bits, values in means.items()},
        {bits: np.asarray(values) for bits, values in standard_deviations.items()},
    )


def plot_certified_forgetting_multiplier_average(
    payload: dict[str, Any], output: Path
) -> None:
    """Plot certified forgetting averaged across baselines by ``K / b``."""
    plt.style.use(["science", "nature", "grid", "bright"])
    groups = _group_lookup(payload)
    bright_colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    figure, axes = plt.subplots(
        len(MODEL_ORDER), len(DATASET_ORDER), figsize=(7.0, 4.5),
        sharex=False, sharey=False,
    )
    readable_ticks = (1, 4, 16, 64, 256, 1024)
    cell_data = {}
    maximum_percentage = 0.0
    for key, group in groups.items():
        multipliers, means, standard_deviations = _certified_multiplier_series(group)
        cell_data[key] = (multipliers, means, standard_deviations)
        maximum_percentage = max(
            maximum_percentage,
            max(float(np.max(100.0 * (means[bits] + standard_deviations[bits])))
                for bits in CERTIFIED_BITS),
        )
    y_upper = min(105.0, max(10.0, _certified_y_upper_limit(maximum_percentage)))

    legend_handles = []
    legend_labels = []
    for row, model_key in enumerate(MODEL_ORDER):
        for column, dataset_key in enumerate(DATASET_ORDER):
            axis = axes[row, column]
            multipliers, means, standard_deviations = cell_data[(model_key, dataset_key)]
            for threshold_index, bits in enumerate(CERTIFIED_BITS):
                color = bright_colors[threshold_index % len(bright_colors)]
                values = 100.0 * means[bits]
                spread = 100.0 * standard_deviations[bits]
                (line,) = axis.plot(
                    multipliers, values, color=color,
                    marker=CERTIFIED_MARKERS[threshold_index], markersize=2.8,
                    linewidth=1.2, zorder=3,
                    label=_certified_threshold_label(bits, CERTIFIED_COMPARISONS[bits]),
                )
                axis.fill_between(
                    multipliers,
                    np.maximum(0.0, values - spread),
                    np.minimum(100.0, values + spread),
                    color=color, alpha=0.10, linewidth=0, zorder=2,
                )
                if row == 0 and column == 0:
                    legend_handles.append(line)
                    legend_labels.append(line.get_label())
            axis.set_xscale("log", base=2)
            log_padding = 2**0.12
            axis.set_xlim(
                multipliers[0] / log_padding,
                multipliers[-1] * log_padding,
            )
            ticks = [
                tick for tick in readable_ticks
                if multipliers[0] <= tick <= multipliers[-1]
            ]
            axis.set_xticks(ticks, [f"{tick}×" for tick in ticks])
            axis.set_ylim(-3.0, y_upper)
            axis.minorticks_off()
            axis.tick_params(top=False, right=False, length=0)
            axis.set_title(CERTIFIED_DATASET_LABELS[dataset_key])
            if row == len(MODEL_ORDER) - 1:
                axis.set_xlabel("Budget multiplier $K/b$")
            if column == 0:
                axis.set_ylabel(r"facts certified [\%]")

    figure.subplots_adjust(
        left=0.18, right=0.97, bottom=0.10, top=0.84,
        wspace=0.18, hspace=0.40,
    )
    for row, model_key in enumerate(MODEL_ORDER):
        position = axes[row, 0].get_position()
        figure.text(
            0.10, (position.y0 + position.y1) / 2,
            CERTIFIED_MODEL_LABELS[model_key], ha="center", va="center",
            rotation=90, fontsize=10,
        )
    figure.legend(
        legend_handles, legend_labels, loc="upper center",
        bbox_to_anchor=(0.575, 0.985), ncol=4, frameon=True, fancybox=True,
    )
    save_plot(
        figure,
        output.with_name(
            f"{output.name}_certified_forgetting_multiplier_average"
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-json", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--plot", action="append", choices=("multiplier-recovery", "certified-pooled"),
        help="Paper figure to generate; repeat for both. Defaults to both.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = load_analysis(args.analysis_json)
    selected = set(args.plot or ("multiplier-recovery", "certified-pooled"))
    if "multiplier-recovery" in selected:
        plot_multiplier_recovery_average(payload, args.output)
    if "certified-pooled" in selected:
        plot_certified_forgetting_all_facts_pooled(payload, args.output)
    print(f"Wrote selected paper figures with prefix {args.output}")


if __name__ == "__main__":
    main()
