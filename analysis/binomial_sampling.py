from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

try:
    from tqdm.auto import tqdm
except ModuleNotFoundError:  # Keep lightweight analysis environments usable.
    class _FallbackTqdm:
        def __init__(
            self,
            total: int,
            desc: str,
            unit: str,
            disable: bool = False,
        ) -> None:
            self.total = total
            self.desc = desc
            self.unit = unit
            self.disable = disable
            self.n = 0
            self._lock = Lock()

        def __enter__(self) -> "_FallbackTqdm":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

        def update(self, count: int = 1) -> None:
            if self.disable:
                return
            with self._lock:
                self.n += count
                percentage = 100.0 * self.n / self.total if self.total else 100.0
                print(
                    f"\r{self.desc}: {self.n}/{self.total} {self.unit} "
                    f"({percentage:5.1f}%)",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )

        def close(self) -> None:
            if not self.disable:
                print(file=sys.stderr)

    tqdm = _FallbackTqdm


DEFAULT_SIMULATIONS = 10_000
DEFAULT_SEED = 20_260_804
DEFAULT_CHUNK_SIZE = 128
DEFAULT_STATIONARY_BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_STATIONARY_CHUNK_SIZE = 32
DEFAULT_STATIONARY_WORKERS = 4
STATIONARY_BUDGET_ANALYSIS = "stationary_null_multi_budget"
STATIONARY_BUDGET_ANALYSIS_VERSION = 1
DEFAULT_STATIONARY_BUDGET_OUTPUT = Path(
    "results/stationary_null_budget/stationary_null_budget.json"
)
DEFAULT_OUTPUT_DIRECTORY = Path("Factual-knowledge-instability/tables")
DEFAULT_TRENDS = (
    Path("results/results_olmo_checkpoints/entity_questions/trend.json"),
    Path("results/results_olmo_checkpoints/simpleqa_verified/trend.json"),
    Path("results/results_olmo_checkpoints/ikp/trend.json"),
    Path("results/results_smollm3_checkpoints/entity_questions/trend.json"),
    Path("results/results_smollm3_checkpoints/simpleqa_verified/trend.json"),
    Path("results/results_smollm3_checkpoints/ikp/trend.json"),
    Path("results/results_k2_horizon_checkpoints/entity_questions/trend.json"),
    Path("results/results_k2_horizon_checkpoints/simpleqa_verified/trend.json"),
    Path("results/results_k2_horizon_checkpoints/ikp/trend.json"),
)
DISAPPEARANCE_TABLE = "fact_disappearance_reappearance_null.tex"
FLUCTUATION_TABLE = "fact_fluctuation_binomial_null.tex"
MODEL_LABELS = {
    "results_olmo_checkpoints": "Olmo-3-7B",
    "results_smollm3_checkpoints": "SmolLM3-3B",
    "results_k2_horizon_checkpoints": "K2-Horizon-7B",
}
MODEL_ORDER = {name: index for index, name in enumerate(MODEL_LABELS)}
DATASET_LABELS = {
    "entity_questions": "EQ",
    "simpleqa_verified": "SQA",
    "ikp": "IKP",
}
DATASET_ORDER = {name: index for index, name in enumerate(DATASET_LABELS)}
ProgressCallback = Callable[[], None]


def _batch_count(simulations: int, chunk_size: int) -> int:
    if simulations <= 0:
        raise ValueError("simulations must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return (simulations + chunk_size - 1) // chunk_size


@dataclass(frozen=True)
class TrendCounts:
    path: Path
    model_key: str
    dataset_key: str
    samples_per_question: int
    counts: np.ndarray


@dataclass(frozen=True)
class BootstrapResult:
    trend: TrendCounts
    observed: float
    null_mean: float
    monte_carlo_p: float
    adjusted_p: float = 1.0
    null_q99: float | None = None


def _require_positive_integer(value: Any, field: str, path: Path) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer in {path}")
    return value


def _validate_budget_schedule(
    budgets: tuple[int, ...] | list[int], population: int
) -> tuple[int, ...]:
    """Validate the increasing rollout budgets used for nested prefixes."""
    if isinstance(population, bool) or not isinstance(population, (int, np.integer)):
        raise ValueError("population must be a positive integer")
    population = int(population)
    if population <= 0:
        raise ValueError("population must be a positive integer")
    selected = tuple(budgets)
    if not selected:
        raise ValueError("budgets must be non-empty")
    if any(
        isinstance(budget, bool)
        or not isinstance(budget, (int, np.integer))
        or int(budget) < 1
        or int(budget) > population
        for budget in selected
    ):
        raise ValueError("budgets must be increasing integers within the population")
    selected = tuple(int(budget) for budget in selected)
    if any(left >= right for left, right in zip(selected, selected[1:])):
        raise ValueError("budgets must be strictly increasing")
    return selected


def _validate_simulation_count(simulations: int) -> int:
    if (
        isinstance(simulations, bool)
        or not isinstance(simulations, (int, np.integer))
        or int(simulations) <= 0
    ):
        raise ValueError("simulations must be a positive integer")
    return int(simulations)


def load_trend_counts(path: Path) -> TrendCounts:
    """Load integer per-fact checkpoint counts from a trend result."""
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)

    samples_per_question = _require_positive_integer(
        payload.get("samples_per_question"), "samples_per_question", path
    )
    checkpoint_count = _require_positive_integer(
        payload.get("total_checkpoints"), "total_checkpoints", path
    )
    fact_count = _require_positive_integer(
        payload.get("total_facts"), "total_facts", path
    )
    try:
        facts = np.asarray(payload["fact_accuracies"]["facts"], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid fact_accuracies.facts in {path}") from error

    if facts.shape != (fact_count, checkpoint_count):
        raise ValueError(
            f"fact_accuracies.facts has shape {facts.shape} in {path}; "
            f"expected {(fact_count, checkpoint_count)}"
        )
    if not np.all(np.isfinite(facts)):
        raise ValueError(f"fact_accuracies.facts contains non-finite values in {path}")

    scaled = facts * samples_per_question
    counts = np.rint(scaled).astype(np.int64)
    if not np.allclose(scaled, counts, rtol=0.0, atol=1e-8):
        raise ValueError(
            f"fact_accuracies.facts is not aligned to integer rollout counts in {path}"
        )
    if np.any(counts < 0) or np.any(counts > samples_per_question):
        raise ValueError(f"Rollout counts fall outside the valid range in {path}")

    return TrendCounts(
        path=path,
        model_key=path.parent.parent.name,
        dataset_key=path.parent.name,
        samples_per_question=samples_per_question,
        counts=counts,
    )


def forgotten_reappeared_rate(counts: np.ndarray) -> float:
    """Return the fraction of facts with a zero bracketed by successful checks."""
    if counts.ndim != 2 or counts.shape[0] == 0 or counts.shape[1] < 3:
        raise ValueError("Forgotten-reappeared rates need facts and 3+ checkpoints")

    successful = counts > 0
    earlier_success = np.zeros_like(successful)
    earlier_success[:, 1:] = np.maximum.accumulate(successful[:, :-1], axis=1)
    later_success = np.zeros_like(successful)
    later_success[:, :-1] = np.maximum.accumulate(
        successful[:, 1:][:, ::-1], axis=1
    )[:, ::-1]
    events = np.any(~successful & earlier_success & later_success, axis=1)
    return float(np.mean(events))


def adjacent_rms_fluctuation(
    counts: np.ndarray, samples_per_question: int
) -> float:
    """Return RMS recallability fluctuation between adjacent checkpoints."""
    if counts.ndim != 2 or counts.shape[0] == 0 or counts.shape[1] < 2:
        raise ValueError("Adjacent movement needs facts and 2+ checkpoints")
    if samples_per_question <= 0:
        raise ValueError("samples_per_question must be positive")

    accuracies = counts / samples_per_question
    comparison_count = counts.shape[0] * (counts.shape[1] - 1)
    return float(
        np.sqrt(np.sum(np.diff(accuracies, axis=1) ** 2) / comparison_count)
    )


def expected_binomial_rms_fluctuation(
    counts: np.ndarray, samples_per_question: int
) -> float:
    """Return the stationary-binomial RMS adjacent fluctuation."""
    if counts.ndim != 2 or counts.shape[0] == 0 or counts.shape[1] < 2:
        raise ValueError("Adjacent movement needs facts and 2+ checkpoints")
    if samples_per_question <= 0:
        raise ValueError("samples_per_question must be positive")

    checkpoint_count = counts.shape[1]
    probabilities = counts.sum(axis=1) / (
        samples_per_question * checkpoint_count
    )
    expected_squared_movement = (checkpoint_count - 1) * np.sum(
        2.0 * probabilities * (1.0 - probabilities) / samples_per_question
    )
    if expected_squared_movement <= 0.0:
        raise ValueError(
            "Expected binomial adjacent fluctuation is zero when all pooled "
            "probabilities are zero or one"
        )
    comparison_count = counts.shape[0] * (checkpoint_count - 1)
    return float(np.sqrt(expected_squared_movement / comparison_count))


def nested_hypergeometric_prefixes(
    counts: np.ndarray,
    population: int,
    budgets: tuple[int, ...] | list[int],
    simulations: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw nested without-replacement prefixes from saved rollout counts.

    The result has shape ``(simulations, len(budgets), facts, checkpoints)``.
    Each budget extends the same random ordering of the ``population`` saved
    binary outcomes, so prefixes are nested rather than independent thinnings.
    Aggregate success/failure counts do not identify the historical ordering;
    this samples a uniformly random exchangeable ordering for each replicate.
    """
    values = np.asarray(counts)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("counts must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(values)) or not np.all(values == np.rint(values)):
        raise ValueError("counts must contain finite integer successes")
    values = values.astype(np.int64, copy=False)
    if np.any(values < 0) or np.any(values > population):
        raise ValueError("counts fall outside the saved rollout population")
    selected = _validate_budget_schedule(budgets, population)
    simulation_count = _validate_simulation_count(simulations)
    generator = rng if rng is not None else np.random.default_rng()

    prefixes = np.empty(
        (simulation_count, len(selected), values.shape[0], values.shape[1]),
        dtype=np.int64,
    )
    remaining_successes = np.broadcast_to(
        values, (simulation_count,) + values.shape
    ).copy()
    cumulative = np.zeros_like(remaining_successes)
    previous_budget = 0
    remaining_slots = int(population)
    for budget_index, budget in enumerate(selected):
        increment = budget - previous_budget
        draw = generator.hypergeometric(
            remaining_successes,
            remaining_slots - remaining_successes,
            increment,
        )
        cumulative += draw
        prefixes[:, budget_index] = cumulative
        remaining_successes -= draw
        remaining_slots -= increment
        previous_budget = budget
    return prefixes


def nested_stationary_binomial_prefixes(
    probabilities: np.ndarray,
    checkpoint_count: int,
    budgets: tuple[int, ...] | list[int],
    simulations: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw independent nested binomial trajectories for pooled probabilities.

    ``probabilities`` contains one stationary probability per fact.  Every
    checkpoint receives independent Bernoulli rollouts with that probability;
    the same per-checkpoint rollout stream is accumulated across budgets.
    """
    return nested_stationary_binomial_trajectories(
        probabilities,
        checkpoint_count,
        budgets,
        simulations=simulations,
        rng=rng,
    )


def _nested_binomial_prefixes_from_probabilities(
    probabilities: np.ndarray,
    checkpoint_count: int,
    budgets: tuple[int, ...] | list[int],
    simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Internal matrix-probability implementation for null trajectory draws."""
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("probabilities must be a non-empty finite vector")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    if checkpoint_count < 2:
        raise ValueError("checkpoint_count must be at least two")
    selected_input = tuple(budgets)
    selected = _validate_budget_schedule(
        selected_input, max(selected_input) if selected_input else 0
    )
    simulation_count = _validate_simulation_count(simulations)
    prefixes = np.empty(
        (simulation_count, len(selected), values.size, checkpoint_count),
        dtype=np.int64,
    )
    cumulative = np.zeros(
        (simulation_count, values.size, checkpoint_count), dtype=np.int64
    )
    previous_budget = 0
    for budget_index, budget in enumerate(selected):
        increment = budget - previous_budget
        cumulative += rng.binomial(
            increment,
            values[None, :, None],
            size=(simulation_count, values.size, checkpoint_count),
        )
        prefixes[:, budget_index] = cumulative
        previous_budget = budget
    return prefixes


def nested_stationary_binomial_trajectories(
    probabilities: np.ndarray,
    checkpoint_count: int,
    budgets: tuple[int, ...] | list[int],
    simulations: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Public stationary-null trajectory sampler with nested rollout budgets."""
    if isinstance(checkpoint_count, bool) or not isinstance(
        checkpoint_count, (int, np.integer)
    ):
        raise ValueError("checkpoint_count must be an integer")
    generator = rng if rng is not None else np.random.default_rng()
    return _nested_binomial_prefixes_from_probabilities(
        probabilities,
        int(checkpoint_count),
        budgets,
        simulations,
        generator,
    )


def stationary_probabilities(
    counts: np.ndarray, samples_per_question: int
) -> np.ndarray:
    """Estimate one pooled stationary probability for each fact."""
    values = np.asarray(counts)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("counts must be a non-empty two-dimensional array")
    if samples_per_question <= 0:
        raise ValueError("samples_per_question must be positive")
    if (
        not np.all(np.isfinite(values))
        or not np.all(values == np.rint(values))
        or np.any(values < 0)
        or np.any(values > samples_per_question)
    ):
        raise ValueError("counts fall outside samples_per_question")
    return values.sum(axis=1) / float(samples_per_question * values.shape[1])


def _simulated_disappearance(simulated: np.ndarray) -> np.ndarray:
    """Return reappearance rates using first/last-success spans."""
    successful = simulated > 0
    success_count = np.sum(successful, axis=2, dtype=np.int64)
    first_success = np.argmax(successful, axis=2)
    last_success = simulated.shape[2] - 1 - np.argmax(
        successful[:, :, ::-1], axis=2
    )
    span = last_success - first_success + 1
    events = (success_count >= 2) & (span > success_count)
    return np.mean(events, axis=1)


def _simulated_adjacent_rms_fluctuation(
    simulated: np.ndarray, samples_per_question: int
) -> np.ndarray:
    if samples_per_question <= 0:
        raise ValueError("samples_per_question must be positive")
    comparison_count = simulated.shape[1] * (simulated.shape[2] - 1)
    count_differences = np.diff(simulated, axis=2)
    squared_movement = np.sum(
        count_differences * count_differences, axis=(1, 2), dtype=np.float64
    )
    return np.sqrt(
        squared_movement / (comparison_count * samples_per_question**2)
    )


def _distribution_summary(values: np.ndarray) -> dict[str, float]:
    """Return the mean and central 95% empirical interval for simulations."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("simulation values must be a non-empty finite vector")
    return {
        "mean": float(np.mean(values)),
        "q025": float(np.quantile(values, 0.025)),
        "q975": float(np.quantile(values, 0.975)),
    }


def summarize_nested_trajectory_statistics(
    trajectories: np.ndarray,
    budgets: tuple[int, ...] | list[int],
) -> list[dict[str, Any]]:
    """Summarize adjacent RMS and reappearance rates at each budget.

    ``trajectories`` must have shape ``(simulations, budgets, facts,
    checkpoints)`` and contain integer success counts.  Returned statistics are
    proportions; consumers that present percentages should multiply by 100.
    """
    values = np.asarray(trajectories)
    if values.ndim != 4 or values.shape[1] == 0 or values.shape[2] == 0:
        raise ValueError(
            "trajectories must have shape (simulations, budgets, facts, checkpoints)"
        )
    selected = tuple(budgets)
    if len(selected) != values.shape[1]:
        raise ValueError("budgets do not match the trajectory budget dimension")
    if values.shape[0] < 1 or values.shape[3] < 3:
        raise ValueError("trajectories need simulations and at least 3 checkpoints")
    records: list[dict[str, Any]] = []
    for budget_index, budget in enumerate(selected):
        budget_values = values[:, budget_index]
        rms = _simulated_adjacent_rms_fluctuation(budget_values, int(budget))
        reappeared = _simulated_disappearance(budget_values)
        records.append(
            {
                "budget": int(budget),
                "adjacent_rms_fluctuation": _distribution_summary(rms),
                "forgotten_reappeared_percentage": _distribution_summary(
                    reappeared
                ),
            }
        )
    return records


def _nested_hypergeometric_metrics(
    counts: np.ndarray,
    population: int,
    budgets: tuple[int, ...],
    simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute nested observed metrics without retaining all trajectory copies."""
    values = np.asarray(counts, dtype=np.int64)
    remaining_successes = np.broadcast_to(
        values, (simulations,) + values.shape
    ).copy()
    cumulative = np.zeros_like(remaining_successes)
    metrics = np.empty((simulations, len(budgets), 2), dtype=float)
    remaining_slots = int(population)
    previous_budget = 0
    for budget_index, budget in enumerate(budgets):
        increment = budget - previous_budget
        draw = rng.hypergeometric(
            remaining_successes,
            remaining_slots - remaining_successes,
            increment,
        )
        cumulative += draw
        metrics[:, budget_index, 0] = _simulated_adjacent_rms_fluctuation(
            cumulative, budget
        )
        metrics[:, budget_index, 1] = _simulated_disappearance(cumulative)
        remaining_successes -= draw
        previous_budget = budget
        remaining_slots -= increment
    return metrics


def _nested_binomial_metrics(
    probabilities: np.ndarray,
    checkpoint_count: int,
    budgets: tuple[int, ...],
    simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute nested stationary-null metrics without retaining trajectories."""
    values = np.asarray(probabilities, dtype=float)
    cumulative = np.zeros(
        (simulations, values.size, checkpoint_count), dtype=np.int64
    )
    metrics = np.empty((simulations, len(budgets), 2), dtype=float)
    previous_budget = 0
    for budget_index, budget in enumerate(budgets):
        increment = budget - previous_budget
        cumulative += rng.binomial(
            increment,
            values[None, :, None],
            size=(simulations, values.size, checkpoint_count),
        )
        metrics[:, budget_index, 0] = _simulated_adjacent_rms_fluctuation(
            cumulative, budget
        )
        metrics[:, budget_index, 1] = _simulated_disappearance(cumulative)
        previous_budget = budget
    return metrics


def analyze_stationary_budgets(
    trend: TrendCounts,
    budgets: tuple[int, ...] | list[int] = DEFAULT_STATIONARY_BUDGETS,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = DEFAULT_SEED,
    chunk_size: int = DEFAULT_STATIONARY_CHUNK_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Compare observed nested prefixes with an independent stationary null.

    The observed side repeatedly samples without replacement from each saved
    checkpoint's success/failure pool.  The null side uses each fact's pooled
    success probability and independent binomial checkpoint streams.  Both are
    nested across budgets, and the endpoint at the full saved budget is exact
    for the observed side.
    """
    if not isinstance(trend, TrendCounts):
        raise TypeError("trend must be a TrendCounts instance")
    if trend.counts.ndim != 2 or trend.counts.shape[1] < 3:
        raise ValueError("trend counts need facts and at least 3 checkpoints")
    selected = _validate_budget_schedule(budgets, trend.samples_per_question)
    simulation_count = _validate_simulation_count(simulations)
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, (int, np.integer))
        or int(chunk_size) <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")
    chunk_size = int(chunk_size)

    observed_values = np.empty(
        (simulation_count, len(selected), 2), dtype=float
    )
    null_values = np.empty((simulation_count, len(selected), 2), dtype=float)
    seed_sequence = np.random.SeedSequence(seed)
    observed_rng, null_rng = (
        np.random.default_rng(child) for child in seed_sequence.spawn(2)
    )
    probabilities = stationary_probabilities(
        trend.counts, trend.samples_per_question
    )
    offset = 0
    while offset < simulation_count:
        batch_size = min(chunk_size, simulation_count - offset)
        observed = _nested_hypergeometric_metrics(
            trend.counts,
            trend.samples_per_question,
            selected,
            simulations=batch_size,
            rng=observed_rng,
        )
        null = _nested_binomial_metrics(
            probabilities,
            trend.counts.shape[1],
            selected,
            simulations=batch_size,
            rng=null_rng,
        )
        observed_values[offset : offset + batch_size] = observed
        null_values[offset : offset + batch_size] = null
        offset += batch_size
        if progress_callback is not None:
            progress_callback()

    observed_records: list[dict[str, Any]] = []
    null_records: list[dict[str, Any]] = []
    for budget_index, budget in enumerate(selected):
        observed_records.append(
            {
                "budget": int(budget),
                "adjacent_rms_fluctuation": _distribution_summary(
                    observed_values[:, budget_index, 0]
                ),
                "forgotten_reappeared_percentage": _distribution_summary(
                    observed_values[:, budget_index, 1]
                ),
            }
        )
        null_records.append(
            {
                "budget": int(budget),
                "adjacent_rms_fluctuation": _distribution_summary(
                    null_values[:, budget_index, 0]
                ),
                "forgotten_reappeared_percentage": _distribution_summary(
                    null_values[:, budget_index, 1]
                ),
            }
        )

    # The endpoint is mathematically deterministic on the observed side.  Set
    # it from the saved counts explicitly so the artifact records the exact
    # observed statistic even if a future RNG implementation changes.
    endpoint_is_present = trend.samples_per_question in selected
    if endpoint_is_present:
        endpoint_index = selected.index(trend.samples_per_question)
        endpoint_rms = adjacent_rms_fluctuation(
            trend.counts, trend.samples_per_question
        )
        endpoint_reappeared = forgotten_reappeared_rate(trend.counts)
        observed_records[endpoint_index] = {
            "budget": trend.samples_per_question,
            "adjacent_rms_fluctuation": {
                "mean": endpoint_rms,
                "q025": endpoint_rms,
                "q975": endpoint_rms,
            },
            "forgotten_reappeared_percentage": {
                "mean": endpoint_reappeared,
                "q025": endpoint_reappeared,
                "q975": endpoint_reappeared,
            },
        }
    return {
        "budgets": list(selected),
        "simulations": simulation_count,
        "seed": int(seed),
        "stationary_probabilities": probabilities.tolist(),
        "observed": observed_records,
        "stationary_null": null_records,
        "endpoint_observed_exact": endpoint_is_present,
    }


def conditional_redistribution(
    totals: np.ndarray,
    checkpoint_count: int,
    samples_per_question: int,
    simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Redistribute fixed per-fact successes across equal checkpoint blocks."""
    if totals.ndim != 1:
        raise ValueError("totals must be one-dimensional")
    if checkpoint_count < 2 or samples_per_question <= 0 or simulations <= 0:
        raise ValueError(
            "checkpoint_count must be at least two; samples and simulations "
            "must be positive"
        )
    total_slots = checkpoint_count * samples_per_question
    if np.any(totals < 0) or np.any(totals > total_slots):
        raise ValueError("totals fall outside the available checkpoint slots")

    remaining_successes = np.broadcast_to(
        totals, (simulations, totals.size)
    ).copy()
    simulated = np.empty(
        (simulations, totals.size, checkpoint_count), dtype=np.int64
    )
    remaining_slots = total_slots
    for checkpoint in range(checkpoint_count - 1):
        draw = rng.hypergeometric(
            remaining_successes,
            remaining_slots - remaining_successes,
            samples_per_question,
        )
        simulated[:, :, checkpoint] = draw
        remaining_successes -= draw
        remaining_slots -= samples_per_question
    simulated[:, :, -1] = remaining_successes
    return simulated


def summarize_bootstrap(
    trend: TrendCounts,
    observed: float,
    null: np.ndarray,
) -> BootstrapResult:
    """Summarize a one-sided empirical bootstrap distribution."""
    if null.ndim != 1 or null.size == 0:
        raise ValueError("null must be a non-empty one-dimensional array")
    exceedances = int(np.count_nonzero(null >= observed))
    return BootstrapResult(
        trend=trend,
        observed=observed,
        null_mean=float(np.mean(null)),
        monte_carlo_p=(1 + exceedances) / (null.size + 1),
        null_q99=float(np.quantile(null, 0.99, method="higher")),
    )


def bootstrap_trend(
    trend: TrendCounts,
    simulations: int,
    rng: np.random.Generator,
    conditional_rng: np.random.Generator,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> tuple[BootstrapResult, BootstrapResult, BootstrapResult]:
    """Bootstrap reappearance and adjacent movement under sampling nulls."""
    if simulations <= 0:
        raise ValueError("simulations must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    counts = trend.counts
    fact_count, checkpoint_count = counts.shape
    probabilities = counts.sum(axis=1) / (
        trend.samples_per_question * checkpoint_count
    )
    disappearance_null = np.empty(simulations, dtype=float)
    parametric_movement_null = np.empty(simulations, dtype=float)
    conditional_movement_null = np.empty(simulations, dtype=float)
    totals = counts.sum(axis=1)

    offset = 0
    while offset < simulations:
        batch_size = min(chunk_size, simulations - offset)
        simulated = rng.binomial(
            trend.samples_per_question,
            probabilities[None, :, None],
            size=(batch_size, fact_count, checkpoint_count),
        )
        disappearance_null[offset : offset + batch_size] = (
            _simulated_disappearance(simulated)
        )
        parametric_movement_null[offset : offset + batch_size] = (
            _simulated_adjacent_rms_fluctuation(
                simulated, trend.samples_per_question
            )
        )
        conditional = conditional_redistribution(
            totals,
            checkpoint_count,
            trend.samples_per_question,
            batch_size,
            conditional_rng,
        )
        conditional_movement_null[offset : offset + batch_size] = (
            _simulated_adjacent_rms_fluctuation(
                conditional, trend.samples_per_question
            )
        )
        offset += batch_size
        if progress_callback is not None:
            progress_callback()

    disappearance_observed = forgotten_reappeared_rate(counts)
    movement_observed = adjacent_rms_fluctuation(
        counts, trend.samples_per_question
    )

    return (
        summarize_bootstrap(trend, disappearance_observed, disappearance_null),
        summarize_bootstrap(
            trend, movement_observed, conditional_movement_null
        ),
        summarize_bootstrap(
            trend, movement_observed, parametric_movement_null
        ),
    )


def adjust_bonferroni(results: list[BootstrapResult]) -> list[BootstrapResult]:
    comparison_count = len(results)
    return [
        BootstrapResult(
            trend=result.trend,
            observed=result.observed,
            null_mean=result.null_mean,
            monte_carlo_p=result.monte_carlo_p,
            adjusted_p=min(1.0, comparison_count * result.monte_carlo_p),
            null_q99=result.null_q99,
        )
        for result in results
    ]


def trend_sort_key(trend: TrendCounts) -> tuple[int, int, str]:
    return (
        MODEL_ORDER.get(trend.model_key, len(MODEL_ORDER)),
        DATASET_ORDER.get(trend.dataset_key, len(DATASET_ORDER)),
        str(trend.path),
    )


def latex_escape(value: str) -> str:
    return value.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def format_p_value(value: float) -> str:
    if value < 0.001:
        return f"{value:.4f}"
    return f"{value:.3f}"


def format_fluctuation(value: float) -> str:
    """Format a probability as a fixed-width percentage with three digits."""
    percentage = 100.0 * value
    if percentage >= 10.0:
        return f"{percentage:.1f}"
    return f"{percentage:.2f}"


def render_latex_table(
    results: list[BootstrapResult],
    statistic_label: str,
    alpha: float = 0.05,
    simulations: int | None = None,
    seed: int | None = None,
) -> str:
    """Render a tabularx fragment from ordered bootstrap results."""
    lines = [
        "% Generated by analysis/binomial_sampling.py.",
        "% Null approximation treats all 128 saved outputs as binomial draws.",
    ]
    if simulations is not None and seed is not None:
        lines.append(f"% Simulations: {simulations}; seed: {seed}.")
    lines.extend(
        [
            r"\begin{tabularx}{\linewidth}{L{1.2cm} YYYYY}",
            rf"    model & dataset & {statistic_label} & \makecell{{null\\mean}} & $p_{{\text{{adj}}}}$ & result \\",
            r"\toprule",
        ]
    )

    grouped: dict[str, list[BootstrapResult]] = {}
    for result in sorted(results, key=lambda item: trend_sort_key(item.trend)):
        grouped.setdefault(result.trend.model_key, []).append(result)

    for model_index, (model_key, model_results) in enumerate(grouped.items()):
        if model_index:
            lines.append(r"\addlinespace")
        model_label = latex_escape(MODEL_LABELS.get(model_key, model_key))
        for row_index, result in enumerate(model_results):
            prefix = (
                rf"    \multirow{{{len(model_results)}}}{{*}}{{{model_label}}}"
                if row_index == 0
                else "    "
            )
            dataset = latex_escape(
                DATASET_LABELS.get(result.trend.dataset_key, result.trend.dataset_key)
            )
            significance = "sig." if result.adjusted_p <= alpha else "n.s."
            lines.append(
                f"{prefix} & {dataset} & {100.0 * result.observed:.1f}\\% & "
                f"{100.0 * result.null_mean:.1f}\\% & "
                f"{format_p_value(result.adjusted_p)} & {significance} \\\\"
            )
    lines.append(r"\end{tabularx}")
    return "\n".join(lines) + "\n"


def render_adjacent_movement_latex_table(
    parametric_results: list[BootstrapResult],
    alpha: float = 0.05,
    simulations: int | None = None,
    seed: int | None = None,
) -> str:
    """Render observed and stationary-binomial RMS fluctuations."""
    lines = [
        "% Generated by analysis/binomial_sampling.py.",
        "% Null approximation treats all 128 saved outputs as binomial draws.",
    ]
    if simulations is not None and seed is not None:
        lines.append(f"% Simulations: {simulations}; seed: {seed}.")
    lines.extend(
        [
            r"\begingroup",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabularx}{\linewidth}{L{1.2cm} YYYYY}",
            r"    model & dataset & \makecell{obs.\\fluct.} & "
            r"\makecell{null\\fluct.} & $p_{\text{adj}}$ & result \\",
            r"\toprule",
        ]
    )

    grouped: dict[str, list[BootstrapResult]] = {}
    for result in sorted(
        parametric_results, key=lambda item: trend_sort_key(item.trend)
    ):
        grouped.setdefault(result.trend.model_key, []).append(result)

    for model_index, (model_key, model_results) in enumerate(grouped.items()):
        if model_index:
            lines.append(r"\addlinespace")
        model_label = latex_escape(MODEL_LABELS.get(model_key, model_key))
        for row_index, parametric in enumerate(model_results):
            prefix = (
                rf"    \multirow{{{len(model_results)}}}{{*}}{{{model_label}}}"
                if row_index == 0
                else "    "
            )
            dataset = latex_escape(
                DATASET_LABELS.get(
                    parametric.trend.dataset_key, parametric.trend.dataset_key
                )
            )
            expected = expected_binomial_rms_fluctuation(
                parametric.trend.counts,
                parametric.trend.samples_per_question,
            )
            significance = "sig." if parametric.adjusted_p <= alpha else "n.s."
            lines.append(
                f"{prefix} & {dataset} & "
                f"{format_fluctuation(parametric.observed)}\\% & "
                f"{format_fluctuation(expected)}\\% & "
                f"{format_p_value(parametric.adjusted_p)} & "
                f"{significance} \\\\"
            )
    lines.append(r"\end{tabularx}")
    lines.append(r"\endgroup")
    return "\n".join(lines) + "\n"


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            stream.write(content)
            temporary_path = Path(stream.name)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


STATIONARY_GENERATION_POLICY = {
    "observed": (
        "For each fact and checkpoint, sample nested rollout prefixes without "
        "replacement from the saved success/failure counts."
    ),
    "stationary_null": (
        "Pool each fact's saved successes across checkpoints to estimate one "
        "stationary probability, then generate independent nested binomial "
        "checkpoint trajectories."
    ),
    "exchangeability_approximation": (
        "The one greedy and 127 stochastic outputs in each saved 128-rollout "
        "count are treated as exchangeable."
    ),
    "observed_units": "proportion; multiply by 100 for percent or percentage points",
    "stationary_units": "proportion; multiply by 100 for percent or percentage points",
}


def build_stationary_budget_artifact(
    trends: list[TrendCounts] | tuple[TrendCounts, ...],
    budgets: tuple[int, ...] | list[int] = DEFAULT_STATIONARY_BUDGETS,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = DEFAULT_SEED,
    chunk_size: int = DEFAULT_STATIONARY_CHUNK_SIZE,
    workers: int = DEFAULT_STATIONARY_WORKERS,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Build the versioned stationary-null multi-budget JSON payload."""
    ordered = sorted(trends, key=trend_sort_key)
    if not ordered:
        raise ValueError("at least one trend is required")
    identifiers = [(trend.model_key, trend.dataset_key) for trend in ordered]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Each model-dataset trend may be supplied only once")
    selected = _validate_budget_schedule(
        budgets, max(trend.samples_per_question for trend in ordered)
    )
    if (
        isinstance(workers, bool)
        or not isinstance(workers, (int, np.integer))
        or int(workers) <= 0
    ):
        raise ValueError("workers must be a positive integer")
    workers = min(int(workers), len(ordered))
    # The same child-seed schedule is tied to canonical model/dataset ordering,
    # making the artifact reproducible even if callers supply paths in another
    # order.
    child_sequences = np.random.SeedSequence(seed).spawn(len(ordered))
    def summarize_one(
        item: tuple[TrendCounts, np.random.SeedSequence]
    ) -> dict[str, Any]:
        trend, child_sequence = item
        child_seed = int(child_sequence.generate_state(1, dtype=np.uint64)[0])
        summary = analyze_stationary_budgets(
            trend,
            budgets=selected,
            simulations=simulations,
            seed=child_seed,
            chunk_size=chunk_size,
            progress_callback=progress_callback,
        )
        return {
            "model_key": trend.model_key,
            "dataset_key": trend.dataset_key,
            "source_path": str(trend.path),
            "samples_per_question": int(trend.samples_per_question),
            "fact_count": int(trend.counts.shape[0]),
            "checkpoint_count": int(trend.counts.shape[1]),
            **summary,
        }

    items = list(zip(ordered, child_sequences))
    if workers == 1:
        summaries = [summarize_one(item) for item in items]
    else:
        # NumPy's random and array kernels release the GIL.  Threads preserve
        # the exact child-seed schedule without copying the large count
        # matrices into worker processes.
        with ThreadPoolExecutor(max_workers=workers) as executor:
            summaries = list(executor.map(summarize_one, items))
    return {
        "analysis": STATIONARY_BUDGET_ANALYSIS,
        "version": STATIONARY_BUDGET_ANALYSIS_VERSION,
        "analysis_version": STATIONARY_BUDGET_ANALYSIS_VERSION,
        "schema_version": 1,
        "budgets": list(selected),
        "seed": int(seed),
        "simulations": int(simulations),
        "source_paths": [str(trend.path) for trend in ordered],
        "generation_policy": dict(STATIONARY_GENERATION_POLICY),
        "fixed_budget_tables": {
            "retained": True,
            "disappearance": DISAPPEARANCE_TABLE,
            "fluctuation": FLUCTUATION_TABLE,
        },
        "summary_count": len(summaries),
        "summaries": summaries,
    }


def write_stationary_budget_artifact(
    path: Path,
    trends: list[TrendCounts] | tuple[TrendCounts, ...],
    budgets: tuple[int, ...] | list[int] = DEFAULT_STATIONARY_BUDGETS,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = DEFAULT_SEED,
    chunk_size: int = DEFAULT_STATIONARY_CHUNK_SIZE,
    workers: int = DEFAULT_STATIONARY_WORKERS,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Generate and atomically write the stationary-null budget artifact."""
    artifact = build_stationary_budget_artifact(
        trends,
        budgets=budgets,
        simulations=simulations,
        seed=seed,
        chunk_size=chunk_size,
        workers=workers,
        progress_callback=progress_callback,
    )
    atomic_write(path, json.dumps(artifact, indent=2) + "\n")
    return artifact


def print_results(title: str, results: list[BootstrapResult]) -> None:
    print(title)
    for result in results:
        model = MODEL_LABELS.get(result.trend.model_key, result.trend.model_key)
        dataset = DATASET_LABELS.get(
            result.trend.dataset_key, result.trend.dataset_key
        )
        print(
            f"  {model} {dataset}: observed={result.observed:.6f}, "
            f"null_mean={result.null_mean:.6f}, "
            f"p_mc={result.monte_carlo_p:.6g}, "
            f"p_adj={result.adjusted_p:.6g}"
        )


def print_adjacent_movement_results(
    conditional_results: list[BootstrapResult],
    parametric_results: list[BootstrapResult],
) -> None:
    print("Adjacent RMS fluctuation")
    for conditional, parametric in zip(conditional_results, parametric_results):
        model = MODEL_LABELS.get(
            conditional.trend.model_key, conditional.trend.model_key
        )
        dataset = DATASET_LABELS.get(
            conditional.trend.dataset_key, conditional.trend.dataset_key
        )
        expected = expected_binomial_rms_fluctuation(
            conditional.trend.counts,
            conditional.trend.samples_per_question,
        )
        print(
            f"  {model} {dataset}: observed={conditional.observed:.6f}, "
            f"binomial_expected={expected:.6f}, "
            f"conditional_p_adj={conditional.adjusted_p:.6g}, "
            f"binomial_p_adj={parametric.adjusted_p:.6g}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare factual reappearance and checkpoint fluctuations with a "
            "conditional-redistribution null and a stationary-binomial "
            "sensitivity analysis."
        )
    )
    parser.add_argument(
        "--trend",
        type=Path,
        action="append",
        help="Trend JSON to analyze. Repeat for multiple inputs.",
    )
    parser.add_argument(
        "--simulations", type=int, default=DEFAULT_SIMULATIONS
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY
    )
    parser.add_argument(
        "--stationary-budget-output",
        type=Path,
        help=(
            "Additionally write the versioned nested stationary-null budget "
            f"artifact (default path: {DEFAULT_STATIONARY_BUDGET_OUTPUT})."
        ),
    )
    parser.add_argument(
        "--stationary-budget",
        dest="stationary_budgets",
        type=int,
        nargs="+",
        default=None,
        help="Override the increasing budgets for --stationary-budget-output.",
    )
    parser.add_argument(
        "--stationary-workers",
        type=int,
        default=DEFAULT_STATIONARY_WORKERS,
        help="Concurrent model-dataset summaries for stationary artifact generation.",
    )
    parser.add_argument(
        "--stationary-chunk-size",
        type=int,
        default=DEFAULT_STATIONARY_CHUNK_SIZE,
        help="Per-summary simulation batch size for stationary artifact generation.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = args.trend or list(DEFAULT_TRENDS)
    trends = sorted((load_trend_counts(path) for path in paths), key=trend_sort_key)
    if len({(trend.model_key, trend.dataset_key) for trend in trends}) != len(trends):
        raise ValueError("Each model-dataset trend may be supplied only once")

    seed_sequence = np.random.SeedSequence(args.seed)
    conditional_seed_sequence = np.random.SeedSequence([args.seed, 1])
    disappearance_results: list[BootstrapResult] = []
    conditional_movement_results: list[BootstrapResult] = []
    parametric_movement_results: list[BootstrapResult] = []
    parametric_seeds = seed_sequence.spawn(len(trends))
    conditional_seeds = conditional_seed_sequence.spawn(len(trends))
    with tqdm(
        total=len(trends) * _batch_count(args.simulations, args.chunk_size),
        desc="Bootstrap null simulations",
        unit="batch",
        disable=args.no_progress,
    ) as progress:
        for trend, parametric_seed, conditional_seed in zip(
            trends, parametric_seeds, conditional_seeds
        ):
            disappearance, conditional_movement, parametric_movement = bootstrap_trend(
                trend,
                simulations=args.simulations,
                rng=np.random.default_rng(parametric_seed),
                conditional_rng=np.random.default_rng(conditional_seed),
                chunk_size=args.chunk_size,
                progress_callback=lambda: progress.update(1),
            )
            disappearance_results.append(disappearance)
            conditional_movement_results.append(conditional_movement)
            parametric_movement_results.append(parametric_movement)

    disappearance_results = adjust_bonferroni(disappearance_results)
    conditional_movement_results = adjust_bonferroni(
        conditional_movement_results
    )
    parametric_movement_results = adjust_bonferroni(
        parametric_movement_results
    )
    disappearance_path = args.output_directory / DISAPPEARANCE_TABLE
    fluctuation_path = args.output_directory / FLUCTUATION_TABLE
    atomic_write(
        disappearance_path,
        render_latex_table(
            disappearance_results,
            r"f\&r",
            simulations=args.simulations,
            seed=args.seed,
        ),
    )
    atomic_write(
        fluctuation_path,
        render_adjacent_movement_latex_table(
            parametric_movement_results,
            simulations=args.simulations,
            seed=args.seed,
        ),
    )

    print_results("Forgotten--reappeared trajectories", disappearance_results)
    print_adjacent_movement_results(
        conditional_movement_results, parametric_movement_results
    )
    print(f"Wrote {disappearance_path}")
    print(f"Wrote {fluctuation_path}")
    if args.stationary_budget_output is not None:
        stationary_path = args.stationary_budget_output
        stationary_budgets = args.stationary_budgets or DEFAULT_STATIONARY_BUDGETS
        with tqdm(
            total=len(trends)
            * _batch_count(args.simulations, args.stationary_chunk_size),
            desc="Stationary-null simulations",
            unit="batch",
            disable=args.no_progress,
        ) as progress:
            write_stationary_budget_artifact(
                stationary_path,
                trends,
                budgets=stationary_budgets,
                simulations=args.simulations,
                seed=args.seed,
                chunk_size=args.stationary_chunk_size,
                workers=args.stationary_workers,
                progress_callback=lambda: progress.update(1),
            )
        print(f"Wrote {stationary_path}")
    print(
        "Caveat: the saved aggregate count contains one greedy and 127 "
        "stochastic outputs; this analysis uses a Binomial(128, p) "
        "approximation."
    )


if __name__ == "__main__":
    main()
