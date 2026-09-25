"""Plot the independent-budget certified-bound heatmap.

The analysis entry point writes one cell per post-training probability and one
record per ``(k_b, k_p)`` pair.  This module deliberately only reads those
recorded medians; it does not rerun the simulation or recompute bounds.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import scienceplots  # noqa: F401  (registers the Science/Nature styles)


ANALYSIS_NAME = "certified_bound_independent_budget"
SCHEMA_VERSION = 1
DEFAULT_INPUT = Path(
    "results/certified_bound_validation/certified_bound_independent_budget.json"
)
DEFAULT_OUTPUT = Path(
    "results/certified_bound_validation/certified_bound_independent_budget_heatmap"
)
def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _probability_matches(value: Any, target: float) -> bool:
    return _is_finite_number(value) and bool(
        np.isclose(float(value), target, rtol=1e-10, atol=1e-12)
    )


def _validate_budget_axis(values: Any, name: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"Artifact field {name!r} must be a sequence")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError(f"Artifact field {name!r} must contain integers")
    try:
        budgets = tuple(int(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Artifact field {name!r} must contain integers") from error
    if not budgets or any(
        isinstance(value, bool) or value <= 0 for value in budgets
    ):
        raise ValueError(f"Artifact field {name!r} must contain positive budgets")
    if len(set(budgets)) != len(budgets) or tuple(sorted(budgets)) != budgets:
        raise ValueError(f"Artifact field {name!r} must be strictly increasing")
    return budgets


def _validate_record(
    record: Any,
    expected_base_budget: int,
    expected_post_budget: int,
    expected_replicates: int,
) -> None:
    if not isinstance(record, Mapping):
        raise ValueError("Each independent-budget record must be an object")
    for key, expected in (
        ("base_budget", expected_base_budget),
        ("post_budget", expected_post_budget),
        ("k_b", expected_base_budget),
        ("k_p", expected_post_budget),
    ):
        if record.get(key) != expected:
            raise ValueError(
                f"Record field {key!r} does not match its budget-grid location"
            )
    if record.get("replicates") != expected_replicates:
        raise ValueError("Record replicate count does not match artifact")
    median = record.get("median_delta_k_tilde", record.get("median"))
    if not _is_finite_number(median):
        raise ValueError("Each heatmap record needs a finite median bound")


def load_artifact(path: Path) -> dict[str, Any]:
    """Load and validate the independent-budget heatmap artifact.

    Validation is intentionally strict about the grid layout because silently
    transposing or dropping a budget would make the annotations misleading.
    Extra analysis metadata is preserved and ignored by the plotting layer.
    """

    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        artifact = json.load(stream)
    if not isinstance(artifact, dict):
        raise ValueError(f"Artifact must contain a JSON object: {path}")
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

    required = ("alpha", "budgets", "cells", "grid", "p_base", "p_post", "replicates")
    missing = [field for field in required if field not in artifact]
    if missing:
        raise ValueError(f"Artifact is missing required fields: {', '.join(missing)}")
    budgets = _validate_budget_axis(artifact["budgets"], "budgets")
    if len(budgets) != 4:
        raise ValueError("The independent-budget heatmap requires four budgets")
    if not _probability_matches(artifact["p_base"], 0.5):
        raise ValueError("The heatmap artifact must use p_base=0.5")
    if not isinstance(artifact["p_post"], Sequence) or isinstance(
        artifact["p_post"], (str, bytes)
    ):
        raise ValueError("Artifact field 'p_post' must be a sequence")
    panel_probabilities = tuple(float(value) for value in artifact["p_post"])
    if len(panel_probabilities) != 3 or any(
        not 0.0 < value < 1.0 for value in panel_probabilities
    ):
        raise ValueError("The heatmap artifact must contain three valid p_post panels")
    if len(set(panel_probabilities)) != len(panel_probabilities):
        raise ValueError("The heatmap p_post panels must be unique")
    if tuple(sorted(panel_probabilities)) != panel_probabilities:
        raise ValueError("The heatmap p_post panels must be ordered increasingly")
    if not isinstance(artifact["replicates"], int) or artifact["replicates"] <= 0:
        raise ValueError("Artifact replicates must be a positive integer")

    grid = artifact["grid"]
    if not isinstance(grid, Mapping):
        raise ValueError("Artifact field 'grid' must be an object")
    if grid.get("shape") != [len(budgets), len(budgets)]:
        raise ValueError("Artifact grid shape does not match the budget axes")
    if tuple(grid.get("base_budgets", ())) != budgets:
        raise ValueError("Artifact grid base budgets do not match budgets")
    if tuple(grid.get("post_budgets", ())) != budgets:
        raise ValueError("Artifact grid post budgets do not match budgets")

    cells = artifact["cells"]
    if not isinstance(cells, list) or len(cells) != len(panel_probabilities):
        raise ValueError("Artifact cells must contain one cell per p_post panel")
    seen_probabilities: list[float] = []
    expected_pairs = {(base, post) for base in budgets for post in budgets}
    for cell_index, cell in enumerate(cells):
        if not isinstance(cell, Mapping):
            raise ValueError("Each independent-budget cell must be an object")
        p_post = cell.get("p_post")
        if not _is_finite_number(p_post) or not 0.0 < float(p_post) < 1.0:
            raise ValueError("Each cell must contain a valid p_post")
        if not _probability_matches(p_post, panel_probabilities[cell_index]):
            raise ValueError("Artifact cells are not ordered like p_post panels")
        seen_probabilities.append(float(p_post))
        if not _probability_matches(cell.get("p_base"), 0.5):
            raise ValueError("Each independent-budget cell must use p_base=0.5")
        records = cell.get("records")
        if not isinstance(records, list) or len(records) != len(expected_pairs):
            raise ValueError("Each p_post cell must contain all 16 budget records")
        observed_pairs: set[tuple[int, int]] = set()
        for record in records:
            if not isinstance(record, Mapping):
                raise ValueError("Each independent-budget record must be an object")
            pair = (record.get("base_budget"), record.get("post_budget"))
            if pair in observed_pairs or pair not in expected_pairs:
                raise ValueError("Independent-budget records do not form a unique 4x4 grid")
            observed_pairs.add(pair)
            _validate_record(
                record,
                int(pair[0]),
                int(pair[1]),
                artifact["replicates"],
            )
        if observed_pairs != expected_pairs:
            raise ValueError("Independent-budget records are missing budget pairs")
    if len(seen_probabilities) != len(set(seen_probabilities)):
        raise ValueError("Artifact cells do not align one-to-one with p_post panels")
    return artifact


def _format_probability(value: float) -> str:
    return f"{value:g}"


def _record_value(record: Mapping[str, Any]) -> float:
    value = record.get("median_delta_k_tilde", record.get("median"))
    if not _is_finite_number(value):
        raise ValueError("Heatmap median must be finite")
    return float(value)


def _cell_matrix(cell: Mapping[str, Any], budgets: tuple[int, ...]) -> np.ndarray:
    records = cell["records"]
    lookup = {
        (int(record["base_budget"]), int(record["post_budget"])): _record_value(record)
        for record in records
    }
    return np.asarray(
        [[lookup[(base, post)] for post in budgets] for base in budgets],
        dtype=float,
    )


def _annotation_color(image: mpl.image.AxesImage, value: float) -> str:
    """Choose black/white text from the rendered cell luminance."""

    normalized = image.norm(value)
    red, green, blue, _ = image.cmap(normalized)
    # Relative luminance is sufficient for the two-color annotation choice.
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "#111111" if luminance > 0.56 else "#ffffff"


def plot_heatmap(artifact: Mapping[str, Any]) -> Figure:
    """Build the three-panel independent-budget median-bound heatmap."""

    # Accept an already-loaded artifact so callers can avoid rereading JSON.
    if not isinstance(artifact, Mapping):
        raise ValueError("artifact must be a mapping")
    budgets = _validate_budget_axis(artifact.get("budgets"), "budgets")
    if len(budgets) != 4:
        raise ValueError("The independent-budget heatmap requires four budgets")
    cells = artifact.get("cells")
    p_post = artifact.get("p_post")
    if not isinstance(cells, list) or not isinstance(p_post, Sequence):
        raise ValueError("artifact must contain cells and p_post")
    if len(cells) != 3 or len(p_post) != 3:
        raise ValueError("The independent-budget heatmap requires three panels")
    matrices = [_cell_matrix(cell, budgets) for cell in cells]
    vmin = float(min(np.min(matrix) for matrix in matrices))
    vmax = float(max(np.max(matrix) for matrix in matrices))
    if not vmin < vmax:
        # A constant payload is still renderable and keeps a valid colorbar.
        pad = max(abs(vmin) * 0.01, 0.01)
        vmin -= pad
        vmax += pad

    with mpl.rc_context():
        plt.style.use(["science", "nature"])
        # SciencePlots enables TeX; mathtext keeps this lightweight and makes
        # PNG/PDF generation independent of an external LaTeX installation.
        mpl.rcParams["text.usetex"] = False
        mpl.rcParams["axes.grid"] = False
        figure, axes = plt.subplots(
            1,
            3,
            figsize=(6.75, 2.45),
            squeeze=False,
            sharex=True,
            sharey=True,
        )
        axes_flat = list(axes[0])
        image = None
        for panel_index, (axis, matrix, probability) in enumerate(
            zip(axes_flat, matrices, p_post)
        ):
            image = axis.imshow(
                matrix,
                aspect="equal",
                interpolation="nearest",
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
            )
            axis.set_xticks(np.arange(len(budgets)), [str(value) for value in budgets])
            axis.set_yticks(np.arange(len(budgets)), [str(value) for value in budgets])
            axis.set_xlabel(r"post-trained budget ($k_p$)")
            axis.set_ylabel(r"base budget ($k_b$)" if panel_index == 0 else "")
            axis.set_title(rf"$p_p={_format_probability(float(probability))}$", pad=4)
            axis.grid(False)
            axis.minorticks_off()
            axis.invert_yaxis()
            axis.tick_params(axis="both", which="major", length=2.5, pad=1.5)
            axis.tick_params(axis="y", which="major", labelleft=True)
            for row in range(matrix.shape[0]):
                for column in range(matrix.shape[1]):
                    axis.text(
                        column,
                        row,
                        f"{matrix[row, column]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6.0,
                        color=_annotation_color(image, matrix[row, column]),
                    )

        assert image is not None
        figure.subplots_adjust(left=0.075, right=0.86, bottom=0.24, top=0.84, wspace=0.24)
        colorbar = figure.colorbar(image, ax=axes_flat, pad=0.035, fraction=0.045)
        colorbar.set_label(r"median certified bound ($\Delta\tilde{K}$)", labelpad=4)
        colorbar.ax.tick_params(length=2.5, pad=1.5)
        colorbar.ax._certified_independent_budget_colorbar = True
        figure._certified_independent_budget_axes = axes_flat
        figure._certified_independent_budget_colorbar = colorbar
        return figure


# Descriptive aliases make the plotting entry point discoverable to callers
# using either the analysis name or the figure name.
plot_independent_budget_heatmap = plot_heatmap
plot_certified_bound_independent_budget = plot_heatmap
load_independent_budget_artifact = load_artifact


def save_plot(figure: Figure, output: Path) -> tuple[Path, Path]:
    """Save one heatmap in the required PDF and PNG formats."""

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = (output.with_suffix(".pdf"), output.with_suffix(".png"))
    figure.savefig(paths[0], bbox_inches="tight")
    figure.savefig(paths[1], dpi=500, bbox_inches="tight")
    for path in paths:
        print(f"Wrote plot to {path}")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the independent-budget certified-bound heatmap."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = load_artifact(args.input)
    figure = plot_heatmap(artifact)
    try:
        save_plot(figure, args.output)
    finally:
        plt.close(figure)


if __name__ == "__main__":
    main()
