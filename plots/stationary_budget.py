"""Plot rollout-budget comparisons with the stationary-binomial null.

The canonical artifact consumed by this module has the following compact
shape (the loader also accepts the common aliases used by analysis scripts)::

    {
        "analysis": "stationary_budget",
        "schema_version": 1,
        "budgets": [1, 2, ..., 128],
        "records": [{
            "model_key": "results_olmo_checkpoints",
            "dataset_key": "entity_questions",
            "adjacent_rms": {
                "observed": [...],
                "stationary": {"mean": [...], "q025": [...], "q975": [...]}
            },
            "forgotten_reappeared": {
                "observed": [...],
                "stationary": {"mean": [...], "q025": [...], "q975": [...]}
            }
        }]
    }

Values are probabilities/fractions in the JSON and are converted to percent
on the figures.  The observed line is the mean of the exchangeable-prefix
subsamples; the shaded interval belongs only to the stationary simulation.
The endpoint at ``k=128`` is therefore whatever exact observed statistic was
recorded by the analysis, rather than an interpolation performed here.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import scienceplots  # noqa: F401  (registers the SciencePlots styles)


ANALYSIS_NAMES = frozenset(
    {
        "stationary_budget",
        "stationary_binomial_budget",
        "binomial_sampling_stationary_budget",
        "binomial_sampling",
        "stationary_null_multi_budget",
    }
)
SCHEMA_VERSION = 1
DEFAULT_INPUT = Path(
    "results/stationary_null_budget/stationary_null_budget.json"
)
DEFAULT_OUTPUT_DIRECTORY = Path("results/stationary_null_budget")
DEFAULT_OUTPUT_PREFIX = "stationary_null_budget"
ADJACENT_OUTPUT_NAME = "stationary_null_budget_adjacent_rms"
REAPPEARED_OUTPUT_NAME = "stationary_null_budget_forgotten_reappeared"
PLOT_EXTENSIONS = (".pdf", ".png")

MODEL_ORDER = (
    "results_olmo_checkpoints",
    "results_smollm3_checkpoints",
    "results_k2_horizon_checkpoints",
)
MODEL_LABELS = {
    "results_olmo_checkpoints": "Olmo-3-7B",
    "results_smollm3_checkpoints": "SmolLM3-3B",
    "results_k2_horizon_checkpoints": "K2-Horizon-7B",
}
DATASET_ORDER = ("entity_questions", "simpleqa_verified", "ikp")
DATASET_LABELS = {
    "entity_questions": "EQ",
    "simpleqa_verified": "SQA",
    "ikp": "IKP",
}
DATASET_DISPLAY_LABELS = {
    "entity_questions": "EntityQuestions",
    "simpleqa_verified": "SimpleQA Verified",
    "ikp": "Incompressible Knowledge Probes",
}

METRIC_ALIASES = {
    "adjacent_rms": (
        "adjacent_rms",
        "adjacent_rms_fluctuation",
        "adjacent_rms_difference",
        "rms_fluctuation",
        "rms",
        "movement",
    ),
    "forgotten_reappeared": (
        "forgotten_reappeared",
        "forgotten_reappeared_rate",
        "forgotten_reappeared_fraction",
        "forgotten_reappeared_facts",
        "forgotten_reappeared_percentage",
        "reappearance_rate",
        "disappearance_reappearance",
    ),
}
METRIC_LABELS = {
    "adjacent_rms": "fluctuation [%]",
    "forgotten_reappeared": "forgotten and reappeared facts [%]",
}
METRIC_TITLES = {
    "adjacent_rms": "fluctuation",
    "forgotten_reappeared": "Forgotten and reappeared facts",
}
LEGEND_LABELS = {
    "adjacent_rms": (
        "Observed fluctuations",
        "Simulated fluctuations",
    ),
    "forgotten_reappeared": (
        "Observed f&r",
        "Simulated f&r",
    ),
}
MODEL_ALIASES = {
    "results_olmo_checkpoints": "results_olmo_checkpoints",
    "olmo_3_7b": "results_olmo_checkpoints",
    "olmo_3_7b_base": "results_olmo_checkpoints",
    "results_smollm3_checkpoints": "results_smollm3_checkpoints",
    "smollm3_3b": "results_smollm3_checkpoints",
    "results_k2_horizon_checkpoints": "results_k2_horizon_checkpoints",
    "k2_horizon_7b": "results_k2_horizon_checkpoints",
    "k2_horizon": "results_k2_horizon_checkpoints",
}
DATASET_ALIASES = {
    "entity_questions": "entity_questions",
    "entityquestions": "entity_questions",
    "eq": "entity_questions",
    "simpleqa_verified": "simpleqa_verified",
    "simpleqaverified": "simpleqa_verified",
    "sqa": "simpleqa_verified",
    "ikp": "ikp",
    "incompressible_knowledge_probes": "ikp",
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or isinstance(value, Mapping):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _canonical_model(value: Any) -> str:
    token = _token(value)
    if token in MODEL_ALIASES:
        return MODEL_ALIASES[token]
    if "smollm3" in token:
        return "results_smollm3_checkpoints"
    if "k2" in token and "horizon" in token:
        return "results_k2_horizon_checkpoints"
    if "olmo" in token:
        return "results_olmo_checkpoints"
    return str(value)


def _canonical_dataset(value: Any) -> str:
    token = _token(value)
    if token in DATASET_ALIASES:
        return DATASET_ALIASES[token]
    if "simpleqa" in token:
        return "simpleqa_verified"
    if "entity" in token:
        return "entity_questions"
    if token == "ikp" or "incompressible" in token:
        return "ikp"
    return str(value)


def _first(mapping: Mapping[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def _sections(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    sections = [record]
    for name in (
        "derived",
        "aggregate",
        "aggregated",
        "summary",
        "estimates",
        "metrics",
        "statistics",
    ):
        value = record.get(name)
        if isinstance(value, Mapping):
            sections.append(value)
    return sections


def _metric_block(record: Mapping[str, Any], metric: str) -> Any:
    aliases = METRIC_ALIASES[metric]
    for section in _sections(record):
        value = _first(section, aliases)
        if value is not None:
            return value
    return None


def _group_records(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize list- and mapping-oriented model/dataset layouts."""

    source: Any = None
    for key in (
        "records",
        "groups",
        "summaries",
        "results",
        "model_dataset_results",
        "model_dataset",
    ):
        if key in payload:
            source = payload[key]
            break
    if source is None and "model" in payload and "dataset" in payload:
        source = [payload]
    if isinstance(source, list):
        return [dict(item) for item in source if isinstance(item, Mapping)]
    if not isinstance(source, Mapping):
        return []

    records: list[dict[str, Any]] = []
    for key, value in source.items():
        if not isinstance(value, Mapping):
            continue
        record = dict(value)
        if any(name in record for name in ("model", "model_key", "model_name")):
            records.append(record)
            continue
        if isinstance(key, str) and "/" in key:
            model, dataset = key.split("/", 1)
            record.setdefault("model_key", model)
            record.setdefault("dataset_key", dataset)
            records.append(record)
            continue
        for nested_key, nested_value in value.items():
            if not isinstance(nested_value, Mapping):
                continue
            nested = dict(nested_value)
            nested.setdefault("model_key", key)
            nested.setdefault("dataset_key", nested_key)
            records.append(nested)
    return records


def _record_identity(record: Mapping[str, Any]) -> tuple[str, str]:
    model = _first(record, ("model_key", "model", "model_name", "family", "model_family"))
    dataset = _first(record, ("dataset_key", "dataset", "dataset_name"))
    if model is None or dataset is None:
        combined = _first(record, ("model_dataset", "key", "label"))
        if combined is not None and "/" in str(combined):
            model, dataset = str(combined).split("/", 1)
    if model is None or dataset is None:
        raise ValueError("Each stationary-budget record needs model and dataset keys")
    return _canonical_model(model), _canonical_dataset(dataset)


def _budget_values(payload: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    raw: Any = _first(payload, ("budgets", "rollout_budgets", "k_values", "budget_grid"))
    if raw is None:
        for record in records:
            raw = _first(record, ("budgets", "rollout_budgets", "k_values", "budget_grid"))
            if raw is not None:
                break
    if isinstance(raw, Mapping):
        raw = list(raw.keys())
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError("Stationary-budget artifact must contain budgets")
    values = np.asarray([_number(value) for value in raw], dtype=float)
    if values.ndim != 1 or values.size == 0 or np.any(~np.isfinite(values)):
        raise ValueError("Artifact budgets must be a non-empty finite sequence")
    if np.any(values <= 0) or np.any(np.diff(values) <= 0):
        raise ValueError("Artifact budgets must be strictly increasing and positive")
    return values


def _point_budget(point: Mapping[str, Any]) -> float | None:
    value = _first(point, ("budget", "k", "rollouts", "rollout_budget", "x"))
    return _number(value)


def _budget_points(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    # ``analysis.binomial_sampling.build_stationary_budget_artifact`` keeps
    # the observed and null distributions in separate budget lists.  Merge
    # matching rows into the point-oriented shape used by the parser below.
    observed_rows = record.get("observed")
    stationary_rows = record.get("stationary_null", record.get("stationary"))
    if isinstance(observed_rows, list) or isinstance(stationary_rows, list):
        observed_by_budget = {
            _point_budget(point): point
            for point in (observed_rows if isinstance(observed_rows, list) else [])
            if isinstance(point, Mapping) and _point_budget(point) is not None
        }
        stationary_by_budget = {
            _point_budget(point): point
            for point in (stationary_rows if isinstance(stationary_rows, list) else [])
            if isinstance(point, Mapping) and _point_budget(point) is not None
        }
        points = []
        for budget in sorted(set(observed_by_budget) | set(stationary_by_budget)):
            merged: dict[str, Any] = {"budget": budget}
            observed = observed_by_budget.get(budget)
            stationary = stationary_by_budget.get(budget)
            if observed is not None:
                merged["observed"] = observed
            if stationary is not None:
                merged["stationary"] = stationary
            points.append(merged)
        if points:
            return points
    for key in (
        "budget_results",
        "budget_records",
        "budget_summaries",
        "points",
        "curve",
        "by_budget",
    ):
        value = record.get(key)
        if isinstance(value, list) and any(isinstance(item, Mapping) and _point_budget(item) is not None for item in value):
            return [item for item in value if isinstance(item, Mapping)]
        if isinstance(value, Mapping):
            points = []
            for key_value, item in value.items():
                if not isinstance(item, Mapping):
                    item = {"value": item}
                point = dict(item)
                point.setdefault("budget", key_value)
                if _point_budget(point) is not None:
                    points.append(point)
            if points:
                return points
    return []


def _find_kind(value: Any, kind: str) -> Any:
    if not isinstance(value, Mapping):
        return value
    if kind == "observed":
        names = ("observed", "subsamples", "observed_subsamples", "empirical", "mean", "estimate", "value", "central")
    else:
        names = ("stationary", "stationary_simulation", "null", "simulation", "mean", "estimate", "value", "central")
    candidate = _first(value, names)
    return value if candidate is None else candidate


def _stat_value(value: Any, kind: str, quantile: str | None = None) -> Any:
    if isinstance(value, Mapping):
        if quantile is not None:
            names = {
                "q025": ("q025", "q2_5", "p025", "quantile_025", "lower", "ci_low", "lo"),
                "q975": ("q975", "q97_5", "p975", "quantile_975", "upper", "ci_high", "hi"),
            }[quantile]
            candidate = _first(value, names)
            if candidate is not None:
                return candidate
        candidate = _find_kind(value, kind)
        if candidate is not value:
            return _stat_value(candidate, kind, quantile)
        candidate = _first(value, ("mean", "estimate", "value", "central", "median"))
        if candidate is not None:
            return _stat_value(candidate, kind, quantile)
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        values = np.asarray(value, dtype=float)
        if values.size == 0:
            return None
        # A per-budget list of replicate values is summarized here.  Canonical
        # artifacts already provide a scalar mean, but this keeps hand-written
        # and intermediate artifacts usable by the plotting CLI.
        if quantile == "q025":
            return float(np.quantile(values, 0.025))
        if quantile == "q975":
            return float(np.quantile(values, 0.975))
        return float(np.mean(values))
    return value


def _vector(value: Any, budgets: np.ndarray, kind: str, quantile: str | None = None) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        # A map from budget to estimate is common in early analysis artifacts.
        budget_keys = {str(int(budget)): budget for budget in budgets}
        if any(key in value for key in budget_keys):
            result = []
            for budget in budgets:
                item = value.get(str(int(budget)), value.get(int(budget)))
                result.append(_stat_value(item, kind, quantile))
            return _coerce_vector(result)
        if quantile is not None:
            names = {
                "q025": ("q025", "q2_5", "p025", "quantile_025", "lower", "ci_low", "lo"),
                "q975": ("q975", "q97_5", "p975", "quantile_975", "upper", "ci_high", "hi"),
            }[quantile]
            quantile_value = _first(value, names)
            if quantile_value is not None:
                return _vector(quantile_value, budgets, kind, None)
        value = _find_kind(value, kind)
        if value is not None and not isinstance(value, Mapping):
            return _vector(value, budgets, kind, quantile)
        if isinstance(value, Mapping):
            return _vector(value, budgets, kind, quantile)
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) != budgets.size:
            # A single list of replicate values is accepted only when it is a
            # per-budget point; otherwise a length mismatch is a schema error.
            return None
        return _coerce_vector([_stat_value(item, kind, quantile) for item in value])
    scalar = _number(value)
    return np.full(budgets.size, scalar, dtype=float) if scalar is not None else None


def _coerce_vector(values: Sequence[Any]) -> np.ndarray | None:
    converted = [_number(value) for value in values]
    if any(value is None for value in converted):
        return None
    return np.asarray(converted, dtype=float)


def _point_value(point: Mapping[str, Any], metric: str, kind: str, quantile: str | None = None) -> Any:
    block = _metric_block(point, metric)
    if block is None:
        source = _first(point, (kind, "stationary_simulation" if kind == "stationary" else "observed_subsamples"))
        if isinstance(source, Mapping):
            block = _metric_block(source, metric)
            if block is None:
                block = source
        else:
            block = source
    if block is None:
        prefixes = ("observed", "subsample", "empirical") if kind == "observed" else ("stationary", "null", "simulation")
        for prefix in prefixes:
            names = tuple(f"{prefix}_{alias}" for alias in METRIC_ALIASES[metric])
            candidate = _first(point, names)
            if candidate is not None:
                block = candidate
                break
    return _stat_value(block, kind, quantile)


def _metric_vectors(record: Mapping[str, Any], metric: str, budgets: np.ndarray) -> dict[str, np.ndarray]:
    points = _budget_points(record)
    if points:
        rows: dict[str, list[Any]] = {"observed": [], "mean": [], "q025": [], "q975": []}
        point_by_budget = {_point_budget(point): point for point in points}
        for budget in budgets:
            point = point_by_budget.get(float(budget))
            if point is None:
                point = point_by_budget.get(int(budget))
            if point is None:
                raise ValueError(f"Missing budget {int(budget)} in {metric} record")
            rows["observed"].append(_point_value(point, metric, "observed"))
            rows["mean"].append(_point_value(point, metric, "stationary"))
            rows["q025"].append(_point_value(point, metric, "stationary", "q025"))
            rows["q975"].append(_point_value(point, metric, "stationary", "q975"))
        vectors = {key: _coerce_vector(value) for key, value in rows.items()}
    else:
        block = _metric_block(record, metric)
        observed_source = None
        stationary_source = None
        if isinstance(block, Mapping):
            observed_source = _first(block, ("observed", "subsamples", "observed_subsamples", "empirical"))
            stationary_source = _first(block, ("stationary", "stationary_simulation", "null", "simulation"))
            if observed_source is None:
                observed_source = block
            if stationary_source is None:
                stationary_source = block
        if observed_source is None:
            observed_source = _first(record, ("observed", "observed_subsamples", "empirical"))
            if isinstance(observed_source, Mapping):
                observed_source = _metric_block(observed_source, metric) or observed_source
        if stationary_source is None:
            stationary_source = _first(record, ("stationary", "stationary_simulation", "null", "simulation"))
            if isinstance(stationary_source, Mapping):
                stationary_source = _metric_block(stationary_source, metric) or stationary_source
        if observed_source is None:
            observed_source = _point_value(record, metric, "observed")
        vectors = {
            "observed": _vector(observed_source, budgets, "observed"),
            "mean": _vector(stationary_source, budgets, "stationary"),
            "q025": _vector(stationary_source, budgets, "stationary", "q025"),
            "q975": _vector(stationary_source, budgets, "stationary", "q975"),
        }
    if vectors["observed"] is None or vectors["mean"] is None:
        raise ValueError(f"Record is missing observed/stationary {metric} curves")
    vectors["q025"] = vectors["q025"] if vectors["q025"] is not None else np.full(budgets.size, np.nan)
    vectors["q975"] = vectors["q975"] if vectors["q975"] is not None else np.full(budgets.size, np.nan)
    for key, values in vectors.items():
        if values is None or values.size != budgets.size:
            raise ValueError(f"Invalid {metric} {key} curve in stationary-budget record")
        if key in ("observed", "mean") and np.any(~np.isfinite(values)):
            raise ValueError(f"Invalid {metric} {key} curve in stationary-budget record")
        if key in ("q025", "q975") and np.any(np.isfinite(values)) and np.any(~np.isfinite(values)):
            raise ValueError(f"Invalid {metric} {key} curve in stationary-budget record")
    return vectors  # type: ignore[return-value]


def normalize_artifact(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a stationary-budget artifact for plotting."""

    if not isinstance(payload, Mapping):
        raise ValueError("Stationary-budget artifact must be a JSON object")
    analysis = payload.get("analysis")
    if analysis is not None and str(analysis) not in ANALYSIS_NAMES:
        raise ValueError(f"Unexpected stationary-budget analysis name: {analysis!r}")
    version = payload.get("schema_version", payload.get("version"))
    if version is not None and int(version) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported stationary-budget schema version: {version!r}")
    records = _group_records(payload)
    if not records:
        raise ValueError("Stationary-budget artifact contains no model/dataset records")
    budgets = _budget_values(payload, records)
    normalized: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        identity = _record_identity(record)
        if identity in normalized:
            raise ValueError(f"Duplicate stationary-budget record for {identity}")
        normalized[identity] = {
            metric: _metric_vectors(record, metric, budgets)
            for metric in METRIC_ALIASES
        }
    expected = {(model, dataset) for model in MODEL_ORDER for dataset in DATASET_ORDER}
    missing = expected - set(normalized)
    if missing:
        missing_text = ", ".join(f"{model}/{dataset}" for model, dataset in sorted(missing))
        raise ValueError(f"Stationary-budget artifact is missing model/dataset panels: {missing_text}")
    return {"budgets": budgets, "records": normalized, "metadata": dict(payload)}


def load_artifact(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    normalize_artifact(payload)
    return payload


load_stationary_budget = load_artifact


def _percent(values: np.ndarray) -> np.ndarray:
    """Convert probabilities or already-percent values to plotted percent."""

    finite = values[np.isfinite(values)]
    if finite.size and np.nanmax(np.abs(finite)) > 1.0 + 1e-12:
        return values.copy()
    return 100.0 * values


def _first_persistent_significant_budget(
    budgets: Sequence[float] | np.ndarray,
    observed: Sequence[float] | np.ndarray,
    q025: Sequence[float] | np.ndarray,
    q975: Sequence[float] | np.ndarray,
) -> float | None:
    """Return the first budget where significance persists through the end.

    The returned budget is the start of the final contiguous suffix for which
    the observed curve is outside the stationary 95% interval.  Rows with
    unavailable interval bounds break persistence, so no earlier budget is
    reported across them.
    """

    values = [
        np.asarray(budgets, dtype=float),
        np.asarray(observed, dtype=float),
        np.asarray(q025, dtype=float),
        np.asarray(q975, dtype=float),
    ]
    if any(value.ndim != 1 for value in values):
        raise ValueError("Significance curves must be one-dimensional")
    if len({value.size for value in values}) != 1:
        raise ValueError("Significance curves must have matching lengths")
    budget_values, observed_values, lower, upper = values
    available = (
        np.isfinite(budget_values)
        & np.isfinite(observed_values)
        & np.isfinite(lower)
        & np.isfinite(upper)
    )
    outside_interval = available & (
        (observed_values < lower) | (observed_values > upper)
    )
    nonsignificant_indices = np.flatnonzero(~outside_interval)
    start = int(nonsignificant_indices[-1]) + 1 if nonsignificant_indices.size else 0
    if start >= budget_values.size:
        return None
    return float(budget_values[start])


# Keep descriptive public aliases for programmatic callers.
first_persistent_significant_budget = _first_persistent_significant_budget
first_significant_budget = _first_persistent_significant_budget


def _style() -> None:
    # ``science`` and ``nature`` provide the compact publication palette and
    # typography.  TeX is disabled after applying them so the CLI remains
    # usable on machines without a LaTeX installation.
    mpl.rcParams.update(mpl.rcParamsDefault)
    plt.style.use(["science", "nature"])
    mpl.rcParams.update(
        {
            "text.usetex": False,
            "font.size": 7.2,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "figure.dpi": 160,
        }
    )


def _make_figure(normalized: Mapping[str, Any], metric: str) -> mpl.figure.Figure:
    _style()
    budgets = np.asarray(normalized["budgets"], dtype=float)
    records = normalized["records"]
    figure, axes = plt.subplots(
        len(MODEL_ORDER),
        len(DATASET_ORDER),
        figsize=(7.6, 6.0),
        squeeze=False,
        sharex=True,
        sharey=False,
    )
    observed_color = "#0072B2"
    stationary_color = "#D55E00"
    significance_color = "#4D4D4D"
    for row, model in enumerate(MODEL_ORDER):
        for column, dataset in enumerate(DATASET_ORDER):
            axis = axes[row, column]
            series = records[(model, dataset)][metric]
            observed = _percent(series["observed"])
            mean = _percent(series["mean"])
            lower = _percent(series["q025"])
            upper = _percent(series["q975"])
            axis.plot(
                budgets,
                observed,
                color=observed_color,
                marker="o",
                markersize=2.8,
                linewidth=1.05,
                label="Observed subsamples",
                zorder=3,
            )
            axis.plot(
                budgets,
                mean,
                color=stationary_color,
                marker="s",
                markersize=2.5,
                linewidth=1.0,
                linestyle="--",
                label="Stationary simulation",
                zorder=3,
            )
            if np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)):
                axis.fill_between(
                    budgets,
                    lower,
                    upper,
                    color=stationary_color,
                    alpha=0.14,
                    linewidth=0,
                    zorder=1,
                )
            significant_budget = _first_persistent_significant_budget(
                budgets,
                series["observed"],
                series["q025"],
                series["q975"],
            )
            if significant_budget is not None:
                axis.axvline(
                    significant_budget,
                    color=significance_color,
                    linestyle=":",
                    linewidth=0.8,
                    zorder=2,
                )
            axis.set_xscale("log", base=2)
            axis.set_xticks(budgets)
            axis.set_xticklabels([str(int(value)) for value in budgets])
            axis.tick_params(axis="x", labelbottom=True)
            axis.minorticks_off()
            axis.grid(axis="y", alpha=0.18, linewidth=0.45)
            axis.set_title(f"{MODEL_LABELS[model]} · {DATASET_LABELS[dataset]}")
            # The shared figure labels below carry the axis information for
            # all panels and avoid repeating long text in the gutters.
    axes[1, 0].set_ylabel(METRIC_LABELS[metric])
    handles = [
        Line2D([0], [0], color=observed_color, marker="o", linewidth=1.05, markersize=3.0, label="Observed subsamples"),
        Line2D([0], [0], color=stationary_color, marker="s", linestyle="--", linewidth=1.0, markersize=2.8, label="Stationary simulation"),
        Line2D(
            [0],
            [0],
            color=significance_color,
            linestyle=":",
            linewidth=0.8,
            label="Significance threshold",
        ),
    ]
    legend_labels = (*LEGEND_LABELS[metric], "Significance threshold")
    figure.legend(
        handles=handles,
        labels=legend_labels,
        loc="upper center",
        # Keep the legend just above the top row of panels while leaving the
        # title clear when ``bbox_inches='tight'`` is used at save time.
        bbox_to_anchor=(0.5, 0.83),
        ncol=3,
        frameon=True,
        fancybox=True,
    )
    # Reserve a dedicated legend band above the top row of panels.
    figure.tight_layout(rect=(0.075, 0.09, 0.995, 0.80), h_pad=1.0, w_pad=0.8)
    figure.supxlabel("rollout budget $k$", x=0.54, y=0.065)
    return figure


def plot_adjacent_rms(payload: Mapping[str, Any], output: Path | None = None) -> mpl.figure.Figure:
    """Build the adjacent-RMS stationary-budget figure."""

    normalized = normalize_artifact(payload)
    figure = _make_figure(normalized, "adjacent_rms")
    if output is not None:
        save_plot(figure, output)
    return figure


def plot_forgotten_reappeared(payload: Mapping[str, Any], output: Path | None = None) -> mpl.figure.Figure:
    """Build the forgotten–reappeared stationary-budget figure."""

    normalized = normalize_artifact(payload)
    figure = _make_figure(normalized, "forgotten_reappeared")
    if output is not None:
        save_plot(figure, output)
    return figure


# Descriptive aliases for callers that use the analysis function's terminology.
plot_adjacent_rms_fluctuation = plot_adjacent_rms
plot_forgotten_reappeared_facts = plot_forgotten_reappeared
plot_forgotten_reappeared_rate = plot_forgotten_reappeared


def plot_artifact(payload: Mapping[str, Any]) -> dict[str, mpl.figure.Figure]:
    """Build both stationary-budget figures without writing files."""

    normalized = normalize_artifact(payload)
    return {
        "adjacent_rms": _make_figure(normalized, "adjacent_rms"),
        "forgotten_reappeared": _make_figure(normalized, "forgotten_reappeared"),
    }


def plot_stationary_budget(
    payload: Mapping[str, Any],
    metric: str | None = None,
    output: Path | None = None,
) -> dict[str, mpl.figure.Figure] | mpl.figure.Figure:
    """Build both figures, or one selected metric for programmatic callers."""

    if metric is None:
        return plot_artifact(payload)
    metric_alias = {
        "adjacent_rms_fluctuation": "adjacent_rms",
        "forgotten_reappeared_rate": "forgotten_reappeared",
        "forgotten_reappeared_percentage": "forgotten_reappeared",
    }.get(metric, metric)
    if metric_alias not in METRIC_ALIASES:
        raise ValueError(f"Unknown stationary-budget metric: {metric!r}")
    if metric_alias == "adjacent_rms":
        return plot_adjacent_rms(payload, output)
    return plot_forgotten_reappeared(payload, output)


def save_plot(figure: mpl.figure.Figure, output: Path) -> list[Path]:
    """Write the requested PDF and PNG versions of a figure."""

    output.parent.mkdir(parents=True, exist_ok=True)
    bbox_extra_artists = [*figure.legends, *figure.texts]
    paths = []
    for extension in PLOT_EXTENSIONS:
        path = output.with_suffix(extension)
        figure.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            bbox_extra_artists=bbox_extra_artists,
        )
        paths.append(path)
        print(f"Wrote plot to {path}")
    return paths


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot stationary-binomial rollout-budget comparisons."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY
    )
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = load_artifact(args.input)
    normalized = normalize_artifact(payload)
    outputs = {
        "adjacent_rms": args.output_directory / f"{args.output_prefix}_adjacent_rms",
        "forgotten_reappeared": args.output_directory / f"{args.output_prefix}_forgotten_reappeared",
    }
    for name in ("adjacent_rms", "forgotten_reappeared"):
        figure = _make_figure(normalized, name)
        try:
            save_plot(figure, outputs[name])
        finally:
            plt.close(figure)


if __name__ == "__main__":
    main()
