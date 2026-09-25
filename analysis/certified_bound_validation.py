"""Validate the certified forgetting bound on a synthetic ground-truth grid.

The simulation mirrors the matched-budget screen used by the paper and compares
three escalation arms:

``reuse``
    Reuse the screening base count and post prefix.
``fresh``
    Use an independent base pool and an independent post pool.
``corrected``
    Reuse the screening pools, but account for the post prefix and the
    zero-excluded base sampling distribution.

The module deliberately stores summaries rather than individual simulated
facts.  This keeps the JSON artifact small while retaining the arrays needed
by the eventual plotting script.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta as beta_distribution
from scipy.stats import binom


ANALYSIS_NAME = "certified_bound_validation"
MATCHED_YIELD_ANALYSIS_NAME = "certified_bound_validation_matched_yield"
INDEPENDENT_BUDGET_ANALYSIS_NAME = "certified_bound_independent_budget"
SCHEMA_VERSION = 1
DEFAULT_ALPHA = 0.05
DEFAULT_K = 128
DEFAULT_BUDGETS = (128, 256, 512, 1024, 2048, 4096)
# Quarter-octave spacing gives smooth curves while retaining exact powers of
# two and avoids redundant rounded values at the low-budget end.
DEFAULT_MATCHED_YIELD_BUDGETS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    11,
    13,
    16,
    19,
    23,
    27,
    32,
    38,
    45,
    54,
    64,
    76,
    91,
    108,
    128,
    152,
    181,
    215,
    256,
    304,
    362,
    431,
    512,
    609,
    724,
    861,
    1024,
    1218,
    1448,
    1722,
    2048,
    2435,
    2896,
    3444,
    4096,
)
DEFAULT_INDEPENDENT_BUDGETS = (128, 256, 512, 1024)
DEFAULT_INDEPENDENT_P_POST = (1e-3, 1e-2, 1e-1)
DEFAULT_P_BASE = (0.008, 0.016, 0.039, 0.102, 0.203, 0.5, 0.75, 0.95)
DEFAULT_P_POST = tuple(np.logspace(-4.0, -0.5, 15).tolist()) + (0.0,)
DEFAULT_REPLICATES = 100_000
# Coverage is the high-resolution readout; callers can lower this for the
# coarse-grid inspection run described in the plan.
DEFAULT_COVERAGE_REPLICATES = 1_000_000
DEFAULT_FDR_POPULATION_SIZE = 1_000
DEFAULT_FDR_REPLICATES = 256
DEFAULT_FDR_BUDGET = 1_024
DEFAULT_SEED = 20_260_917
DEFAULT_OUTPUT = Path(
    "results/certified_bound_validation/certified_bound_validation.json"
)
DEFAULT_MATCHED_YIELD_OUTPUT = Path(
    "results/certified_bound_validation/"
    "certified_bound_validation_matched_yield.json"
)
DEFAULT_INDEPENDENT_BUDGET_OUTPUT = Path(
    "results/certified_bound_validation/"
    "certified_bound_independent_budget.json"
)
ARMS = ("reuse", "fresh", "corrected")


def _validate_probability(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one")
    return value


def _validate_positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_counts(
    successes: Any, trials: int, name: str = "successes"
) -> np.ndarray:
    trials = _validate_positive_integer(trials, "trials")
    values = np.asarray(successes)
    if values.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if np.issubdtype(values.dtype, np.floating):
        if np.any(~np.isfinite(values)) or np.any(values != np.floor(values)):
            raise ValueError(f"{name} must contain integer counts")
    if np.any(values < 0) or np.any(values > trials):
        raise ValueError(f"{name} must lie between zero and {trials}")
    return values.astype(np.int64, copy=False)


def clopper_pearson_lower_bound(
    successes: Any, trials: int, alpha: float = DEFAULT_ALPHA / 2.0
) -> float | np.ndarray:
    """Return the one-sided Clopper--Pearson lower bound.

    ``alpha`` is the lower-tail error probability, rather than the joint
    error probability used by :func:`certified_bits`.
    """
    alpha = _validate_probability(alpha, "alpha")
    values = _validate_counts(successes, trials)
    result = np.zeros(values.shape, dtype=float)
    positive = values > 0
    result[positive] = beta_distribution.ppf(
        alpha, values[positive], trials - values[positive] + 1
    )
    return float(result) if np.asarray(successes).ndim == 0 else result


def clopper_pearson_upper_bound(
    successes: Any, trials: int, alpha: float = DEFAULT_ALPHA
) -> float | np.ndarray:
    """Return the general one-sided Clopper--Pearson upper bound.

    For zero successes this is the exact rule-of-three expression.  ``alpha``
    is the upper-tail error probability and is intentionally not split here;
    callers constructing a joint bound should pass ``alpha / 2``.
    """
    alpha = _validate_probability(alpha, "alpha")
    values = _validate_counts(successes, trials)
    result = np.ones(values.shape, dtype=float)
    zero = values == 0
    result[zero] = zero_success_upper_bound(trials, alpha)
    middle = (values > 0) & (values < trials)
    result[middle] = beta_distribution.ppf(
        1.0 - alpha, values[middle] + 1, trials - values[middle]
    )
    return float(result) if np.asarray(successes).ndim == 0 else result


def zero_success_upper_bound(
    trials: int, alpha: float = DEFAULT_ALPHA
) -> float:
    """Return the one-sided upper bound after zero successes.

    ``alpha=0.05`` reproduces the rule-of-three values in the estimator
    discussion.  Zero trials produce the vacuous bound one, which is needed by
    the corrected arm at the screening budget ``K == k``.
    """
    if isinstance(trials, bool) or not isinstance(trials, (int, np.integer)):
        raise ValueError("trials must be a non-negative integer")
    if trials < 0:
        raise ValueError("trials must be a non-negative integer")
    alpha = _validate_probability(alpha, "alpha")
    if trials == 0:
        return 1.0
    return float(-np.expm1(math.log(alpha) / int(trials)))


def u_k(trials: int, alpha: float = DEFAULT_ALPHA) -> float:
    """Short alias for :func:`zero_success_upper_bound`."""
    return zero_success_upper_bound(trials, alpha)


def certified_bits(
    base_successes: Any,
    base_trials: int,
    post_trials: int,
    alpha: float = DEFAULT_ALPHA,
) -> float | np.ndarray:
    """Return certified bits for zero post successes.

    The two one-sided bounds each use ``alpha / 2``.  Non-positive lower
    bounds are represented as ``-inf`` so they cannot certify a loss.
    """
    alpha = _validate_probability(alpha, "alpha")
    if isinstance(post_trials, bool) or not isinstance(
        post_trials, (int, np.integer)
    ) or post_trials < 0:
        raise ValueError("post_trials must be a non-negative integer")
    lower = np.asarray(
        clopper_pearson_lower_bound(
            base_successes, base_trials, alpha=alpha / 2.0
        ),
        dtype=float,
    )
    upper = zero_success_upper_bound(post_trials, alpha=alpha / 2.0)
    result = np.full(lower.shape, -np.inf, dtype=float)
    positive = lower > 0.0
    result[positive] = np.log2(lower[positive] / upper)
    return float(result) if np.asarray(base_successes).ndim == 0 else result


def matched_certified_bits(
    base_successes: Any,
    post_successes: Any,
    trials: int,
    alpha: float = DEFAULT_ALPHA,
) -> float | np.ndarray:
    """Return certified bits from matched, full-budget observations.

    Unlike :func:`certified_bits`, this uses the general one-sided
    Clopper--Pearson upper bound for the post-trained model, so observations
    with one or more correct post-trained rollouts remain reportable.  Both
    models receive ``trials`` rollouts; a zero base count consequently yields
    the honest value ``-inf`` because the lower bound on ``p_base`` is zero.
    """
    return independent_budget_certified_bits(
        base_successes,
        trials,
        post_successes,
        trials,
        alpha=alpha,
    )


def independent_budget_certified_bits(
    base_successes: Any,
    base_trials: int | None = None,
    post_successes: Any | None = None,
    post_trials: int | None = None,
    alpha: float = DEFAULT_ALPHA,
    *,
    k_b: int | None = None,
    k_p: int | None = None,
) -> float | np.ndarray:
    """Return certified bits for independently budgeted observations.

    The base and post-trained counts may come from different rollout budgets.
    The lower bound on ``p_base`` and upper bound on ``p_post`` both use the
    existing split-alpha one-sided Clopper--Pearson construction.  Counts must
    have the same shape because each pair represents one fact.  When
    ``base_trials == post_trials`` this is exactly the estimator returned by
    :func:`matched_certified_bits`.
    """
    if k_b is not None:
        if base_trials is not None:
            raise ValueError("pass only one of base_trials and k_b")
        base_trials = k_b
    if k_p is not None:
        if post_trials is not None:
            raise ValueError("pass only one of post_trials and k_p")
        post_trials = k_p
    if base_trials is None or post_trials is None:
        raise ValueError("both base_trials/k_b and post_trials/k_p are required")
    alpha = _validate_probability(alpha, "alpha")
    base_trials = _validate_positive_integer(base_trials, "base_trials")
    post_trials = _validate_positive_integer(post_trials, "post_trials")
    base_values = _validate_counts(base_successes, base_trials, "base_successes")
    post_values = _validate_counts(post_successes, post_trials, "post_successes")
    if base_values.shape != post_values.shape:
        raise ValueError("base_successes and post_successes must have the same shape")

    lower = np.asarray(
        clopper_pearson_lower_bound(
            base_values, base_trials, alpha=alpha / 2.0
        ),
        dtype=float,
    )
    upper = np.asarray(
        clopper_pearson_upper_bound(
            post_values, post_trials, alpha=alpha / 2.0
        ),
        dtype=float,
    )
    result = np.full(base_values.shape, -np.inf, dtype=float)
    positive_lower = lower > 0.0
    result[positive_lower] = np.log2(
        lower[positive_lower] / upper[positive_lower]
    )
    scalar = np.asarray(base_successes).ndim == 0
    return float(result) if scalar else result


# These aliases keep the public API discoverable under the two natural names
# used for this estimator in analysis notes and downstream scripts.
independent_certified_bits = independent_budget_certified_bits
certified_bits_independent_budget = independent_budget_certified_bits


def _truncated_lower_bound_scalar(
    successes: int, trials: int, alpha: float
) -> float:
    """Invert the binomial CDF conditional on observing at least one success."""
    if successes <= 1:
        return 0.0

    def conditional_cdf(candidate: float) -> float:
        no_success = (1.0 - candidate) ** trials
        denominator = 1.0 - no_success
        if denominator == 0.0:
            return 1.0
        numerator = binom.cdf(successes - 1, trials, candidate) - no_success
        return float(numerator / denominator)

    return float(
        brentq(
            lambda candidate: conditional_cdf(candidate) - alpha,
            np.nextafter(0.0, 1.0),
            1.0,
            xtol=1e-14,
            rtol=1e-14,
        )
    )


def truncated_binomial_lower_bounds(
    trials: int, alpha: float = DEFAULT_ALPHA / 2.0
) -> np.ndarray:
    """Return lower bounds for counts sampled conditional on ``C >= 1``.

    Index ``c`` of the returned array is the lower bound after observing
    ``C == c``.  Counts zero and one have a zero lower bound: after conditioning
    on a positive count, one success supplies no positive one-sided lower bound.
    """
    trials = _validate_positive_integer(trials, "trials")
    alpha = _validate_probability(alpha, "alpha")
    return np.asarray(
        [
            _truncated_lower_bound_scalar(count, trials, alpha)
            for count in range(trials + 1)
        ],
        dtype=float,
    )


def corrected_certified_bits(
    base_successes: Any,
    base_trials: int,
    post_fresh_trials: int,
    truncated_base_bounds: np.ndarray | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> float | np.ndarray:
    """Return the corrected-arm bits after reusing a screened prefix."""
    alpha = _validate_probability(alpha, "alpha")
    values = _validate_counts(base_successes, base_trials)
    if post_fresh_trials < 0:
        raise ValueError("post_fresh_trials must be non-negative")
    if truncated_base_bounds is None:
        truncated_base_bounds = truncated_binomial_lower_bounds(
            base_trials, alpha=alpha / 2.0
        )
    bounds = np.asarray(truncated_base_bounds, dtype=float)
    if bounds.shape != (base_trials + 1,):
        raise ValueError("truncated_base_bounds has the wrong shape")
    lower = bounds[values]
    upper = zero_success_upper_bound(post_fresh_trials, alpha=alpha / 2.0)
    result = np.full(values.shape, -np.inf, dtype=float)
    positive = lower > 0.0
    result[positive] = np.log2(lower[positive] / upper)
    return float(result) if np.asarray(base_successes).ndim == 0 else result


def _nested_binomial_counts(
    rng: np.random.Generator,
    probabilities: float | np.ndarray,
    budgets: Iterable[int],
    start_budget: int,
    size: int,
) -> dict[int, np.ndarray]:
    """Draw nested binomial prefix counts at the requested budgets."""
    budgets = tuple(int(budget) for budget in budgets)
    if not budgets or any(budget < start_budget for budget in budgets):
        raise ValueError("budgets must be non-empty and at least start_budget")
    counts: np.ndarray | None = None
    previous = start_budget
    result: dict[int, np.ndarray] = {}
    for budget in budgets:
        increment = budget - previous
        if increment < 0:
            raise ValueError("budgets must be increasing")
        draw = rng.binomial(increment, probabilities, size=size)
        if counts is None:
            counts = np.asarray(draw, dtype=np.int64)
        else:
            counts = counts + np.asarray(draw, dtype=np.int64)
        result[budget] = counts.copy()
        previous = budget
    return result


def _quantile_summary(values: np.ndarray) -> dict[str, Any] | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    q25, median, q75 = np.quantile(finite, [0.25, 0.5, 0.75])
    return {
        "count": int(finite.size),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
    }


def _all_fact_quantile_summary(values: np.ndarray) -> dict[str, Any] | None:
    """Summarize all facts, retaining ``-inf`` as a JSON-safe ``None``."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    finite = np.sort(values[np.isfinite(values)])
    negative_infinite_count = int(np.count_nonzero(np.isneginf(values)))

    def quantile_or_none(probability: float) -> float | None:
        position = probability * (values.size - 1)
        if position < negative_infinite_count:
            return None
        finite_position = position - negative_infinite_count
        lower_index = int(np.floor(finite_position))
        upper_index = int(np.ceil(finite_position))
        if lower_index >= finite.size:
            return None
        if upper_index >= finite.size:
            upper_index = finite.size - 1
        weight = finite_position - lower_index
        return float(
            finite[lower_index]
            + weight * (finite[upper_index] - finite[lower_index])
        )

    return {
        "count": int(values.size),
        "finite_count": int(finite.size),
        "q25": quantile_or_none(0.25),
        "median": quantile_or_none(0.5),
        "q75": quantile_or_none(0.75),
    }


def _coverage_summary(
    reportable: np.ndarray,
    bits: np.ndarray,
    true_delta: float | None,
) -> dict[str, Any] | None:
    if true_delta is None:
        return None
    covered = (~reportable) | (bits <= true_delta)
    reportable_count = int(np.count_nonzero(reportable))
    return {
        "covered_count": int(np.count_nonzero(covered)),
        "total_count": int(reportable.size),
        "fraction": float(np.mean(covered)),
        "reported_set_covered_count": int(np.count_nonzero(reportable & (bits <= true_delta))),
        "reported_set_count": reportable_count,
        "reported_set_fraction": (
            float(np.mean(bits[reportable] <= true_delta))
            if reportable_count
            else None
        ),
    }


def _mean_bits_all_screened(
    screening: np.ndarray, bits: np.ndarray
) -> float | None:
    """Average nonnegative finite bounds across every screened fact."""
    screened_bits = np.asarray(bits, dtype=float)[
        np.asarray(screening, dtype=bool)
    ]
    if screened_bits.size == 0:
        return None
    clamped = np.where(
        np.isfinite(screened_bits) & (screened_bits > 0.0),
        screened_bits,
        0.0,
    )
    return float(np.mean(clamped))


def _arm_record(
    *,
    arm: str,
    budget: int,
    screening: np.ndarray,
    post_successes: np.ndarray,
    base_successes: np.ndarray,
    base_lower_bounds: np.ndarray,
    post_bound_trials: int,
    true_delta: float | None,
    alpha: float,
    collect_distributions: bool,
    threshold_bits: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    reportable = screening & (post_successes == 0)
    reelicited = screening & (post_successes > 0)
    lower = base_lower_bounds[base_successes]
    upper = zero_success_upper_bound(post_bound_trials, alpha=alpha / 2.0)
    bits = np.full(base_successes.shape, -np.inf, dtype=float)
    positive_lower = reportable & (lower > 0.0)
    bits[positive_lower] = np.log2(lower[positive_lower] / upper)

    screen_count = int(np.count_nonzero(screening))
    reportable_count = int(np.count_nonzero(reportable))
    denominator = screen_count if screen_count else 1
    thresholds = []
    for threshold in threshold_bits:
        count = int(np.count_nonzero(reportable & (bits >= threshold)))
        thresholds.append(
            {
                "bits": threshold,
                "count": count,
                "fraction_of_screened": float(count / denominator)
                if screen_count
                else 0.0,
            }
        )

    unresolvable = reportable & (bits <= 0.0)
    sub_bit = reportable & (bits > 0.0) & (bits < 1.0)
    certified = reportable & (bits >= 1.0)
    record: dict[str, Any] = {
        "budget": int(budget),
        "post_bound_trials": int(post_bound_trials),
        "reported_count": reportable_count,
        "reported_fraction_all_facts": float(np.mean(reportable)),
        "mean_bits_all_screened": _mean_bits_all_screened(screening, bits),
        "partition": {
            "reelicited_count": int(np.count_nonzero(reelicited)),
            "reelicited_fraction_of_screened": float(
                np.count_nonzero(reelicited) / denominator
            )
            if screen_count
            else 0.0,
            "unresolvable_count": int(np.count_nonzero(unresolvable)),
            "unresolvable_fraction_of_screened": float(
                np.count_nonzero(unresolvable) / denominator
            )
            if screen_count
            else 0.0,
            "sub_bit_count": int(np.count_nonzero(sub_bit)),
            "sub_bit_fraction_of_screened": float(
                np.count_nonzero(sub_bit) / denominator
            )
            if screen_count
            else 0.0,
            "certified_count": int(np.count_nonzero(certified)),
            "certified_fraction_of_screened": float(
                np.count_nonzero(certified) / denominator
            )
            if screen_count
            else 0.0,
        },
        "thresholds": thresholds,
        "coverage": _coverage_summary(reportable, bits, true_delta),
    }
    if collect_distributions:
        record["certified_bits"] = _quantile_summary(bits[reportable])
        record["slack_bits"] = (
            _quantile_summary(true_delta - bits[reportable])
            if true_delta is not None
            else None
        )
    return record


def _matched_record(
    *,
    budget: int,
    base_successes: np.ndarray,
    post_successes: np.ndarray,
    true_delta: float | None,
    alpha: float,
    collect_distributions: bool,
) -> dict[str, Any]:
    """Summarize the matched-budget estimator over every simulated fact."""
    bits = np.asarray(
        matched_certified_bits(
            base_successes,
            post_successes,
            budget,
            alpha=alpha,
        ),
        dtype=float,
    )
    finite = np.isfinite(bits)
    total = int(bits.size)
    finite_count = int(np.count_nonzero(finite))
    record: dict[str, Any] = {
        "budget": int(budget),
        "base_trials": int(budget),
        "post_trials": int(budget),
        "reported_count": total,
        "reported_fraction_all_facts": 1.0,
        "mean_bits_all_screened": _mean_bits_all_screened(
            np.ones(bits.shape, dtype=bool), bits
        ),
        "finite_count": finite_count,
        "unresolvable_count": total - finite_count,
        "unresolvable_fraction": float(1.0 - finite_count / total),
        "coverage": _coverage_summary(
            np.ones(bits.shape, dtype=bool), bits, true_delta
        ),
    }
    if collect_distributions:
        record["certified_bits"] = _quantile_summary(bits)
        record["all_fact_certified_bits"] = _all_fact_quantile_summary(bits)
        record["slack_bits"] = (
            _quantile_summary(true_delta - bits)
            if true_delta is not None
            else None
        )
    return record


def simulate_cell(
    p_base: float,
    p_post: float,
    *,
    replicates: int = DEFAULT_REPLICATES,
    alpha: float = DEFAULT_ALPHA,
    k: int = DEFAULT_K,
    budgets: Iterable[int] = DEFAULT_BUDGETS,
    rng: np.random.Generator | None = None,
    collect_distributions: bool = True,
) -> dict[str, Any]:
    """Simulate one ``(p_base, p_post)`` grid cell for all three arms."""
    p_base = _validate_probability(p_base, "p_base")
    if not 0.0 <= float(p_post) <= 1.0:
        raise ValueError("p_post must lie between zero and one")
    p_post = float(p_post)
    replicates = _validate_positive_integer(replicates, "replicates")
    alpha = _validate_probability(alpha, "alpha")
    k = _validate_positive_integer(k, "k")
    budgets = tuple(int(budget) for budget in budgets)
    if not budgets or tuple(sorted(budgets)) != budgets:
        raise ValueError("budgets must be non-empty and increasing")
    if any(budget < k for budget in budgets):
        raise ValueError("every budget must be at least k")
    rng = rng or np.random.default_rng()

    base_screen = rng.binomial(k, p_base, size=replicates).astype(np.int64)
    post_screen = rng.binomial(k, p_post, size=replicates).astype(np.int64)
    screening = (base_screen >= 1) & (post_screen == 0)
    standard_bounds = np.asarray(
        clopper_pearson_lower_bound(
            np.arange(k + 1), k, alpha=alpha / 2.0
        )
    )
    truncated_bounds = truncated_binomial_lower_bounds(k, alpha=alpha / 2.0)

    # The extra post rollouts for reuse/corrected are nested after the screen.
    post_extra = _nested_binomial_counts(
        rng, p_post, budgets, start_budget=k, size=replicates
    )
    # The fresh arm discards the screening prefix and draws its own nested pool.
    post_fresh = _nested_binomial_counts(
        rng, p_post, budgets, start_budget=0, size=replicates
    )
    base_fresh = rng.binomial(k, p_base, size=replicates).astype(np.int64)

    true_delta = math.log2(p_base / p_post) if p_post > 0.0 else None
    arms: dict[str, dict[str, Any]] = {arm: {"records": []} for arm in ARMS}
    for budget in budgets:
        if budget == k:
            extra_successes = np.zeros(replicates, dtype=np.int64)
        else:
            extra_successes = post_extra[budget]
        fresh_successes = post_fresh[budget]
        arms["reuse"]["records"].append(
            _arm_record(
                arm="reuse",
                budget=budget,
                screening=screening,
                post_successes=extra_successes,
                base_successes=base_screen,
                base_lower_bounds=standard_bounds,
                post_bound_trials=budget,
                true_delta=true_delta,
                alpha=alpha,
                collect_distributions=collect_distributions,
            )
        )
        arms["fresh"]["records"].append(
            _arm_record(
                arm="fresh",
                budget=budget,
                screening=screening,
                post_successes=fresh_successes,
                base_successes=base_fresh,
                base_lower_bounds=standard_bounds,
                post_bound_trials=budget,
                true_delta=true_delta,
                alpha=alpha,
                collect_distributions=collect_distributions,
            )
        )
        arms["corrected"]["records"].append(
            _arm_record(
                arm="corrected",
                budget=budget,
                screening=screening,
                post_successes=extra_successes,
                base_successes=base_screen,
                base_lower_bounds=truncated_bounds,
                post_bound_trials=budget - k,
                true_delta=true_delta,
                alpha=alpha,
                collect_distributions=collect_distributions,
            )
        )

    screen_count = int(np.count_nonzero(screening))
    result = {
        "p_base": p_base,
        "p_post": p_post,
        "true_delta_bits": true_delta,
        "replicates": replicates,
        "screened_count": screen_count,
        "screened_fraction": float(np.mean(screening)),
        "naive_binary_label_coverage": 0.0 if true_delta is not None else None,
        "arms": arms,
    }
    return result


def simulate_matched_cell(
    p_base: float,
    p_post: float,
    *,
    replicates: int = DEFAULT_REPLICATES,
    alpha: float = DEFAULT_ALPHA,
    budgets: Iterable[int] = DEFAULT_BUDGETS,
    rng: np.random.Generator | None = None,
    collect_distributions: bool = True,
) -> dict[str, Any]:
    """Simulate the full matched-budget estimator for every fact.

    Each simulated fact receives a nested rollout stream for the base model
    and an independent nested stream for the post-trained model.  At budget
    ``K`` both streams are evaluated at their first ``K`` rollouts, and the
    general one-sided CP bounds are used for all post counts, not only zero.
    No screening or reportability filter is applied.
    """
    p_base = _validate_probability(p_base, "p_base")
    if not 0.0 <= float(p_post) <= 1.0:
        raise ValueError("p_post must lie between zero and one")
    p_post = float(p_post)
    replicates = _validate_positive_integer(replicates, "replicates")
    alpha = _validate_probability(alpha, "alpha")
    budgets = tuple(int(budget) for budget in budgets)
    if not budgets or tuple(sorted(budgets)) != budgets:
        raise ValueError("budgets must be non-empty and increasing")
    if any(budget <= 0 for budget in budgets):
        raise ValueError("budgets must be positive")
    rng = rng or np.random.default_rng()

    base_counts = _nested_binomial_counts(
        rng, p_base, budgets, start_budget=0, size=replicates
    )
    post_counts = _nested_binomial_counts(
        rng, p_post, budgets, start_budget=0, size=replicates
    )
    true_delta = math.log2(p_base / p_post) if p_post > 0.0 else None
    records = [
        _matched_record(
            budget=budget,
            base_successes=base_counts[budget],
            post_successes=post_counts[budget],
            true_delta=true_delta,
            alpha=alpha,
            collect_distributions=collect_distributions,
        )
        for budget in budgets
    ]
    return {
        "p_base": p_base,
        "p_post": p_post,
        "true_delta_bits": true_delta,
        "replicates": replicates,
        "protocol": "matched base/post budgets; all facts; full CP bounds",
        "records": records,
    }


def _validate_increasing_budgets(
    budgets: Iterable[int], name: str = "budgets"
) -> tuple[int, ...]:
    """Validate and materialize a non-empty, strictly increasing budget grid."""
    raw = tuple(budgets)
    if not raw:
        raise ValueError(f"{name} must be non-empty")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        for value in raw
    ):
        raise ValueError(f"{name} must contain integers")
    values = tuple(int(value) for value in raw)
    if any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain positive integers")
    if tuple(sorted(set(values))) != values:
        raise ValueError(f"{name} must be strictly increasing")
    return values


def _independent_budget_record(
    *,
    base_budget: int,
    post_budget: int,
    base_successes: np.ndarray,
    post_successes: np.ndarray,
    alpha: float,
    p_base: float,
    p_post: float,
    seed: int | None,
    replicates: int,
) -> dict[str, Any]:
    """Summarize one cell of the independent-budget simulation."""
    bits = np.asarray(
        independent_budget_certified_bits(
            base_successes,
            base_budget,
            post_successes,
            post_budget,
            alpha=alpha,
        ),
        dtype=float,
    )
    finite = np.isfinite(bits)
    finite_values = bits[finite]
    finite_count = int(finite_values.size)
    nonfinite_count = int(bits.size - finite_count)
    if finite_count:
        quantiles: dict[str, float | None] = {
            "q025": float(np.quantile(finite_values, 0.025)),
            "q25": float(np.quantile(finite_values, 0.25)),
            "q50": float(np.quantile(finite_values, 0.50)),
            "median": float(np.median(finite_values)),
            "q75": float(np.quantile(finite_values, 0.75)),
            "q975": float(np.quantile(finite_values, 0.975)),
        }
        median = quantiles["median"]
    else:
        quantiles = {
            "q025": None,
            "q25": None,
            "q50": None,
            "median": None,
            "q75": None,
            "q975": None,
        }
        median = None
    true_delta = math.log2(p_base / p_post)
    return {
        "base_budget": int(base_budget),
        "post_budget": int(post_budget),
        "k_b": int(base_budget),
        "k_p": int(post_budget),
        "median_delta_k_tilde": median,
        "median_certified_bits": median,
        "median": median,
        "quantiles": quantiles,
        "finite_count": finite_count,
        "nonfinite_count": nonfinite_count,
        "finite_fraction": float(finite_count / bits.size),
        "true_delta_k": true_delta,
        "true_delta_bits": true_delta,
        "seed": int(seed) if seed is not None else None,
        "replicates": int(replicates),
    }


def simulate_independent_budget_cell(
    p_base: float,
    p_post: float,
    *,
    budgets: Iterable[int] = DEFAULT_INDEPENDENT_BUDGETS,
    replicates: int = DEFAULT_REPLICATES,
    alpha: float = DEFAULT_ALPHA,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Simulate one paired nested-stream independent-budget grid.

    One nested base stream and one independent nested post stream are drawn
    for every replicate.  Every ``(k_b, k_p)`` record then reuses the
    corresponding prefixes, so the resulting 4x4 grid is paired across both
    budget axes rather than made from unrelated Monte Carlo draws.
    """
    p_base = _validate_probability(p_base, "p_base")
    p_post = _validate_probability(p_post, "p_post")
    budgets = _validate_increasing_budgets(budgets)
    replicates = _validate_positive_integer(replicates, "replicates")
    alpha = _validate_probability(alpha, "alpha")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        seed = int(seed)
    if seed is not None and rng is not None:
        raise ValueError("pass either seed or rng, not both")
    rng = rng if rng is not None else np.random.default_rng(seed)

    base_counts = _nested_binomial_counts(
        rng, p_base, budgets, start_budget=0, size=replicates
    )
    post_counts = _nested_binomial_counts(
        rng, p_post, budgets, start_budget=0, size=replicates
    )
    records = [
        _independent_budget_record(
            base_budget=base_budget,
            post_budget=post_budget,
            base_successes=base_counts[base_budget],
            post_successes=post_counts[post_budget],
            alpha=alpha,
            p_base=p_base,
            p_post=p_post,
            seed=seed,
            replicates=replicates,
        )
        for base_budget in budgets
        for post_budget in budgets
    ]
    true_delta = math.log2(p_base / p_post)
    return {
        "p_base": p_base,
        "p_post": p_post,
        "true_delta_k": true_delta,
        "true_delta_bits": true_delta,
        "alpha": alpha,
        "alpha_split": {"base": alpha / 2.0, "post": alpha / 2.0},
        "budgets": list(budgets),
        "replicates": replicates,
        "seed": seed,
        "records": records,
        "shape": [len(budgets), len(budgets)],
        "protocol": "paired nested base/post streams; independent budgets; full CP bounds",
    }


def build_independent_budget_artifact(
    *,
    p_base: float = 0.5,
    p_post_grid: Iterable[float] = DEFAULT_INDEPENDENT_P_POST,
    budgets: Iterable[int] = DEFAULT_INDEPENDENT_BUDGETS,
    replicates: int = DEFAULT_REPLICATES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build the seeded independent-budget certified-bound artifact."""
    p_base = _validate_probability(p_base, "p_base")
    p_post_grid = tuple(float(value) for value in p_post_grid)
    if not p_post_grid:
        raise ValueError("p_post_grid must be non-empty")
    if len(set(p_post_grid)) != len(p_post_grid):
        raise ValueError("p_post_grid must contain unique probabilities")
    if tuple(sorted(p_post_grid)) != p_post_grid:
        raise ValueError("p_post_grid must be increasing")
    for index, value in enumerate(p_post_grid):
        _validate_probability(value, f"p_post_grid[{index}]")
    budgets = _validate_increasing_budgets(budgets)
    replicates = _validate_positive_integer(replicates, "replicates")
    alpha = _validate_probability(alpha, "alpha")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    seed = int(seed)

    root_seed = np.random.SeedSequence(seed)
    children = root_seed.spawn(len(p_post_grid))
    cells = []
    cell_seeds: list[int] = []
    for p_post, child in zip(p_post_grid, children):
        cell_seed = int(child.generate_state(1, dtype=np.uint64)[0])
        cell_seeds.append(cell_seed)
        cells.append(
            simulate_independent_budget_cell(
                p_base,
                p_post,
                budgets=budgets,
                replicates=replicates,
                alpha=alpha,
                seed=cell_seed,
            )
        )
    return {
        "analysis": INDEPENDENT_BUDGET_ANALYSIS_NAME,
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "alpha": alpha,
        "alpha_split": {"base": alpha / 2.0, "post": alpha / 2.0},
        "p_base": p_base,
        "p_post": list(p_post_grid),
        "budgets": list(budgets),
        "grid": {
            "p_base": p_base,
            "p_post": list(p_post_grid),
            "base_budgets": list(budgets),
            "post_budgets": list(budgets),
            "shape": [len(budgets), len(budgets)],
        },
        "replicates": replicates,
        "cell_seeds": cell_seeds,
        "cells": cells,
        "protocol": "paired nested base/post streams; independent budgets; full CP bounds",
    }


# Short aliases for callers that use the analysis name rather than the
# artifact-oriented name.
simulate_independent_budget_grid = build_independent_budget_artifact
build_budget_grid_artifact = build_independent_budget_artifact


def build_matched_yield_artifact(
    *,
    p_base: float = 0.5,
    p_post: float = 1e-3,
    budgets: Iterable[int] = DEFAULT_MATCHED_YIELD_BUDGETS,
    replicates: int = DEFAULT_REPLICATES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Simulate yield when the base and post budgets are always matched.

    At every ``k`` in ``budgets``, both models receive exactly ``k`` rollouts.
    The same matched-budget counts define the screen and the certificate, so
    there is no later escalation and consequently no re-elicitation category.
    Nested prefixes are used across ``k`` to represent one growing rollout
    stream per simulated fact.
    """
    p_base = _validate_probability(p_base, "p_base")
    p_post = _validate_probability(p_post, "p_post")
    budgets = tuple(int(budget) for budget in budgets)
    if not budgets or tuple(sorted(set(budgets))) != budgets:
        raise ValueError("budgets must be non-empty, unique, and increasing")
    if any(budget <= 0 for budget in budgets):
        raise ValueError("budgets must be positive")
    replicates = _validate_positive_integer(replicates, "replicates")
    alpha = _validate_probability(alpha, "alpha")

    rng = np.random.default_rng(seed)
    base_counts = _nested_binomial_counts(
        rng, p_base, budgets, start_budget=0, size=replicates
    )
    post_counts = _nested_binomial_counts(
        rng, p_post, budgets, start_budget=0, size=replicates
    )
    true_delta = math.log2(p_base / p_post)
    records: list[dict[str, Any]] = []

    for budget in budgets:
        base = base_counts[budget]
        post = post_counts[budget]
        screening = (base >= 1) & (post == 0)
        standard_bounds = np.asarray(
            clopper_pearson_lower_bound(
                np.arange(budget + 1), budget, alpha=alpha / 2.0
            )
        )
        record = _arm_record(
            arm="matched",
            budget=budget,
            screening=screening,
            post_successes=post,
            base_successes=base,
            base_lower_bounds=standard_bounds,
            post_bound_trials=budget,
            true_delta=true_delta,
            alpha=alpha,
            collect_distributions=False,
        )
        record["screened_count"] = int(np.count_nonzero(screening))
        record["screened_fraction_all_facts"] = float(np.mean(screening))
        records.append(record)

    return {
        "analysis": MATCHED_YIELD_ANALYSIS_NAME,
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "alpha": alpha,
        "alpha_split": {"base": alpha / 2.0, "post": alpha / 2.0},
        "p_base": p_base,
        "p_post": p_post,
        "true_delta_bits": true_delta,
        "budgets": list(budgets),
        "replicates": replicates,
        "records": records,
        "protocol": "matched base/post budgets; no escalation",
    }


def _merge_coverage(
    primary: dict[str, Any], coverage: dict[str, Any]
) -> dict[str, Any]:
    """Replace only coverage fields in a primary cell summary."""
    merged = dict(primary)
    merged["coverage_replicates"] = coverage["replicates"]
    merged_arms: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        primary_arm = dict(primary["arms"][arm])
        primary_records = []
        for primary_record, coverage_record in zip(
            primary["arms"][arm]["records"],
            coverage["arms"][arm]["records"],
        ):
            record = dict(primary_record)
            record["coverage"] = coverage_record["coverage"]
            primary_records.append(record)
        primary_arm["records"] = primary_records
        merged_arms[arm] = primary_arm
    merged["arms"] = merged_arms
    return merged


def _bh_rejections(p_values: np.ndarray, alpha: float) -> np.ndarray:
    """Return Benjamini--Hochberg rejections for one population."""
    order = np.argsort(p_values, kind="mergesort")
    sorted_values = p_values[order]
    critical = alpha * np.arange(1, sorted_values.size + 1) / sorted_values.size
    passing = np.flatnonzero(sorted_values <= critical)
    rejected = np.zeros(sorted_values.size, dtype=bool)
    if passing.size:
        rejected[order[: passing[-1] + 1]] = True
    return rejected


def _p_value_from_bounds(
    base_successes: int,
    base_trials: int,
    post_successes: int,
    post_trials: int,
    *,
    threshold_bits: float,
    truncated_base: bool,
    alpha_upper: float = 1.0 - 1e-12,
) -> float:
    """Invert the joint CP certification rule for one observed fact.

    This is the nominal p-value used only for the multiplicity diagnostic.  A
    value is the smallest joint error level at which the corresponding fact
    certifies ``threshold_bits``.  Non-reportable observations are assigned one
    by the caller because the production protocol only escalates screened,
    zero-success facts.
    """
    if post_trials <= 0:
        return 1.0
    target = 2.0**threshold_bits

    def ratio_at(level: float) -> float:
        lower = (
            _truncated_lower_bound_scalar(base_successes, base_trials, level / 2.0)
            if truncated_base
            else float(
                clopper_pearson_lower_bound(
                    base_successes, base_trials, alpha=level / 2.0
                )
            )
        )
        upper = float(
            clopper_pearson_upper_bound(
                post_successes, post_trials, alpha=level / 2.0
            )
        )
        return lower / upper if upper > 0.0 else math.inf

    if ratio_at(alpha_upper) < target:
        return 1.0
    lower_level = 1e-12
    if ratio_at(lower_level) >= target:
        return lower_level
    return float(
        brentq(
            lambda level: ratio_at(level) - target,
            lower_level,
            alpha_upper,
            xtol=1e-10,
            rtol=1e-10,
        )
    )


def _fdr_p_value_lookup(
    *,
    base_trials: int,
    post_trials: int,
    threshold_bits: float,
    truncated_base: bool,
) -> np.ndarray:
    return np.asarray(
        [
            _p_value_from_bounds(
                count,
                base_trials,
                0,
                post_trials,
                threshold_bits=threshold_bits,
                truncated_base=truncated_base,
            )
            for count in range(base_trials + 1)
        ],
        dtype=float,
    )


def simulate_fdr_table(
    *,
    alpha: float = DEFAULT_ALPHA,
    k: int = DEFAULT_K,
    budget: int = DEFAULT_FDR_BUDGET,
    population_size: int = DEFAULT_FDR_POPULATION_SIZE,
    population_replicates: int = DEFAULT_FDR_REPLICATES,
    seed: int = DEFAULT_SEED,
    threshold_bits: float = 1.0,
) -> dict[str, Any]:
    """Simulate BH/FDR rows for a simple forgotten/retained mixture.

    The mixture is intentionally explicit rather than a prior over the main
    ground-truth grid: ``p_base=0.5``, ``p_post=0.001`` is genuinely forgotten at
    the one-bit threshold and ``p_post=0.4`` is retained.  Screening is still
    applied before the p-values enter BH, so the table exposes the selection
    effect rather than silently removing it.
    """
    alpha = _validate_probability(alpha, "alpha")
    k = _validate_positive_integer(k, "k")
    budget = _validate_positive_integer(budget, "budget")
    if budget < k:
        raise ValueError("budget must be at least k")
    population_size = _validate_positive_integer(population_size, "population_size")
    population_replicates = _validate_positive_integer(
        population_replicates, "population_replicates"
    )
    rng = np.random.default_rng(seed)
    prevalences = (0.0, 0.1, 0.5, 0.9, 1.0)
    p_base = 0.5
    p_post_forgotten = 0.001
    p_post_retained = 0.4
    lookups = {
        "reuse": _fdr_p_value_lookup(
            base_trials=k,
            post_trials=budget,
            threshold_bits=threshold_bits,
            truncated_base=False,
        ),
        "fresh": _fdr_p_value_lookup(
            base_trials=k,
            post_trials=budget,
            threshold_bits=threshold_bits,
            truncated_base=False,
        ),
        "corrected": _fdr_p_value_lookup(
            base_trials=k,
            post_trials=budget - k,
            threshold_bits=threshold_bits,
            truncated_base=True,
        ),
    }
    rows: list[dict[str, Any]] = []
    for prevalence in prevalences:
        for arm in ARMS:
            fdr_values: list[float] = []
            rejection_counts: list[int] = []
            for _ in range(population_replicates):
                forgotten = rng.random(population_size) < prevalence
                probabilities = np.where(
                    forgotten, p_post_forgotten, p_post_retained
                )
                base_screen = rng.binomial(k, p_base, population_size)
                post_screen = rng.binomial(k, probabilities)
                screening = (base_screen >= 1) & (post_screen == 0)
                if arm == "fresh":
                    base_observed = rng.binomial(k, p_base, population_size)
                    post_observed = rng.binomial(budget, probabilities)
                    p_values = np.ones(population_size, dtype=float)
                    p_values[screening & (post_observed == 0)] = lookups[arm][
                        base_observed[screening & (post_observed == 0)]
                    ]
                else:
                    post_observed = rng.binomial(
                        budget - k, probabilities
                    )
                    reportable = screening & (post_observed == 0)
                    p_values = np.ones(population_size, dtype=float)
                    if arm == "reuse":
                        p_values[reportable] = lookups[arm][base_screen[reportable]]
                    else:
                        p_values[reportable] = lookups[arm][base_screen[reportable]]
                rejected = _bh_rejections(p_values, alpha)
                false_discoveries = int(np.count_nonzero(rejected & ~forgotten))
                total_discoveries = int(np.count_nonzero(rejected))
                fdr_values.append(
                    false_discoveries / total_discoveries
                    if total_discoveries
                    else 0.0
                )
                rejection_counts.append(total_discoveries)
            values = np.asarray(fdr_values, dtype=float)
            rows.append(
                {
                    "arm": arm,
                    "forgotten_prevalence": prevalence,
                    "mean_realized_fdr": float(np.mean(values)),
                    "q95_realized_fdr": float(np.quantile(values, 0.95)),
                    "max_realized_fdr": float(np.max(values)),
                    "fraction_populations_above_alpha": float(
                        np.mean(values > alpha)
                    ),
                    "mean_discoveries": float(np.mean(rejection_counts)),
                }
            )
    return {
        "alpha": alpha,
        "threshold_bits": threshold_bits,
        "population_size": population_size,
        "population_replicates": population_replicates,
        "budget": budget,
        "screen_budget": k,
        "mixture": {
            "p_base": p_base,
            "p_post_forgotten": p_post_forgotten,
            "p_post_retained": p_post_retained,
        },
        "rows": rows,
    }


def build_artifact(
    *,
    alpha: float = DEFAULT_ALPHA,
    k: int = DEFAULT_K,
    budgets: Iterable[int] = DEFAULT_BUDGETS,
    p_base_grid: Iterable[float] = DEFAULT_P_BASE,
    p_post_grid: Iterable[float] = DEFAULT_P_POST,
    replicates: int = DEFAULT_REPLICATES,
    coverage_replicates: int = DEFAULT_COVERAGE_REPLICATES,
    seed: int = DEFAULT_SEED,
    fdr_replicates: int = DEFAULT_FDR_REPLICATES,
) -> dict[str, Any]:
    """Run the synthetic validation and return its versioned JSON payload."""
    alpha = _validate_probability(alpha, "alpha")
    k = _validate_positive_integer(k, "k")
    budgets = tuple(int(budget) for budget in budgets)
    p_base_grid = tuple(float(value) for value in p_base_grid)
    p_post_grid = tuple(float(value) for value in p_post_grid)
    if not p_base_grid or not p_post_grid:
        raise ValueError("ground-truth grids must be non-empty")
    replicates = _validate_positive_integer(replicates, "replicates")
    coverage_replicates = _validate_positive_integer(
        coverage_replicates, "coverage_replicates"
    )
    root_seed = np.random.SeedSequence(seed)
    # Each cell has independent streams for the screened-arm validation and
    # the matched all-facts validation, with optional higher-resolution
    # higher-resolution coverage streams for the screened-arm protocol.  The
    # matched tightness distribution only needs its primary stream.
    cell_seeds = root_seed.spawn(len(p_base_grid) * len(p_post_grid) * 3)
    cells: list[dict[str, Any]] = []
    seed_index = 0
    for p_base in p_base_grid:
        for p_post in p_post_grid:
            primary = simulate_cell(
                p_base,
                p_post,
                replicates=replicates,
                alpha=alpha,
                k=k,
                budgets=budgets,
                rng=np.random.default_rng(cell_seeds[seed_index]),
                collect_distributions=True,
            )
            seed_index += 1
            matched = simulate_matched_cell(
                p_base,
                p_post,
                replicates=replicates,
                alpha=alpha,
                budgets=budgets,
                rng=np.random.default_rng(cell_seeds[seed_index]),
                collect_distributions=True,
            )
            seed_index += 1
            if coverage_replicates != replicates:
                coverage = simulate_cell(
                    p_base,
                    p_post,
                    replicates=coverage_replicates,
                    alpha=alpha,
                    k=k,
                    budgets=budgets,
                    rng=np.random.default_rng(cell_seeds[seed_index]),
                    collect_distributions=False,
                )
                primary = _merge_coverage(primary, coverage)
                seed_index += 1
            else:
                primary["coverage_replicates"] = replicates
                seed_index += 1
            matched["coverage_replicates"] = replicates
            primary["matched"] = matched
            cells.append(primary)

    fdr = simulate_fdr_table(
        alpha=alpha,
        k=k,
        budget=max(budgets),
        population_replicates=fdr_replicates,
        seed=seed + 1,
    )
    return {
        "analysis": ANALYSIS_NAME,
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "alpha": alpha,
        "alpha_split": {"base": alpha / 2.0, "post": alpha / 2.0},
        "screen_budget": k,
        "budgets": list(budgets),
        "arms": list(ARMS),
        "grid": {
            "p_base": list(p_base_grid),
            "p_post": list(p_post_grid),
        },
        "replicates": replicates,
        "coverage_replicates": coverage_replicates,
        "tightness_protocol": (
            "matched base/post budgets; all facts; full one-sided "
            "Clopper-Pearson bounds"
        ),
        "cells": cells,
        "fdr": fdr,
    }


def write_artifact(artifact: dict[str, Any], output: Path) -> None:
    """Write an artifact atomically enough for a single-process analysis run."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the certified forgetting bound on a synthetic binomial "
            "ground-truth grid."
        )
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--screen-budget", type=int, default=DEFAULT_K)
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=list(DEFAULT_BUDGETS),
        help="Escalated post budgets, all at least the screening budget.",
    )
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument(
        "--coverage-replicates", type=int, default=DEFAULT_COVERAGE_REPLICATES
    )
    parser.add_argument("--fdr-replicates", type=int, default=DEFAULT_FDR_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = build_artifact(
        alpha=args.alpha,
        k=args.screen_budget,
        budgets=args.budgets,
        replicates=args.replicates,
        coverage_replicates=args.coverage_replicates,
        seed=args.seed,
        fdr_replicates=args.fdr_replicates,
    )
    write_artifact(artifact, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
