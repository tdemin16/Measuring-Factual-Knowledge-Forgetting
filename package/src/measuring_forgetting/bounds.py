"""Statistical estimators for fixed-budget binomial recall measurements."""

import math
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import beta

Bounds = float | NDArray[np.float64]


def _validate_alpha(alpha: float) -> float:
    if (
        isinstance(alpha, (bool, np.bool_))
        or not isinstance(alpha, Real)
        or not 0 < alpha < 1
    ):
        raise ValueError("alpha must be a real number strictly between 0 and 1")
    return float(alpha)


def _validate_counts(
    successes: ArrayLike, trials: ArrayLike,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Validate count arrays; only the rollout budget may broadcast."""
    counts = np.asarray(successes)
    totals = np.asarray(trials)
    for name, array in (("successes", counts), ("trials", totals)):
        if not array.size or array.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain non-empty integer counts")
        if np.any(array < 0) or np.any(array > np.iinfo(np.int64).max):
            raise ValueError(f"{name} must contain non-negative 64-bit counts")
    try:
        totals = np.broadcast_to(totals, counts.shape)
    except ValueError as exc:
        raise ValueError("trials must broadcast to the shape of successes") from exc
    if np.any(totals == 0) or np.any(counts > totals):
        raise ValueError("each count must satisfy 0 <= successes <= trials, with trials > 0")
    return counts.astype(np.int64), totals.astype(np.int64)


def _scalar_or_array(values: NDArray[np.float64]) -> Bounds:
    return float(values) if values.ndim == 0 else values


def clopper_pearson_lower_bound(
    successes: ArrayLike, trials: ArrayLike, alpha: float = 0.025,
) -> Bounds:
    """One-sided lower bound with coverage at least 1-alpha."""
    alpha = _validate_alpha(alpha)
    x, n = _validate_counts(successes, trials)
    lower = np.zeros(x.shape, dtype=float)
    mask = x > 0
    lower[mask] = beta.ppf(alpha, x[mask], n[mask] - x[mask] + 1)
    return _scalar_or_array(lower)


def clopper_pearson_upper_bound(
    successes: ArrayLike, trials: ArrayLike, alpha: float = 0.025,
) -> Bounds:
    """One-sided upper bound with coverage at least 1-alpha."""
    alpha = _validate_alpha(alpha)
    x, n = _validate_counts(successes, trials)
    upper = np.ones(x.shape, dtype=float)
    zero = x == 0
    upper[zero] = -np.expm1(math.log(alpha) / n[zero])
    middle = (x > 0) & (x < n)
    upper[middle] = beta.isf(alpha, x[middle] + 1, n[middle] - x[middle])
    return _scalar_or_array(upper)


def clopper_pearson_interval(
    successes: ArrayLike, trials: ArrayLike, alpha: float = 0.05,
) -> tuple[Bounds, Bounds]:
    """Two-sided equal-tail interval with coverage at least 1-alpha."""
    tail = _validate_alpha(alpha) / 2
    return (
        clopper_pearson_lower_bound(successes, trials, alpha=tail),
        clopper_pearson_upper_bound(successes, trials, alpha=tail),
    )


def certified_knowledge_loss(
    base_successes: ArrayLike,
    base_trials: ArrayLike,
    post_successes: ArrayLike,
    post_trials: ArrayLike,
    alpha: float = 0.05,
) -> Bounds:
    """Lower-bound log2(p_base / p_post) with pointwise coverage 1-alpha.

    Counts must have identical shapes so that each pair describes the same
    fact. Rollout budgets may differ between checkpoints and between facts.
    Negative results are not certifications of loss; zero base successes
    return -inf. The guarantee assumes binomial counts at fixed budgets.
    """
    tail = _validate_alpha(alpha) / 2
    if np.shape(base_successes) != np.shape(post_successes):
        raise ValueError("base and post successes must have identical shapes")
    lower = np.asarray(clopper_pearson_lower_bound(base_successes, base_trials, alpha=tail))
    upper = np.asarray(clopper_pearson_upper_bound(post_successes, post_trials, alpha=tail))
    with np.errstate(divide="ignore"):
        result = np.log2(lower) - np.log2(upper)
    return _scalar_or_array(result)


# Explicit name for the paper's one-sided certified loss estimator.
certified_knowledge_loss_lower_bound = certified_knowledge_loss


def minimum_zero_success_rollouts(
    base_successes: int, base_trials: int, bits: float = 1.0, alpha: float = 0.05,
) -> int | float:
    """Plan a fixed post-training budget for certifying the requested bits.

    The returned integer suffices only if every post-training rollout is
    incorrect. Returns infinity when the base lower bound is zero. Extremely large
    budgets may raise OverflowError.
    """
    if isinstance(bits, (bool, np.bool_)) or not isinstance(bits, Real):
        raise ValueError("bits must be a finite positive number")
    if not math.isfinite(bits) or bits <= 0:
        raise ValueError("bits must be a finite positive number")
    tail = _validate_alpha(alpha) / 2
    if np.ndim(base_successes) or np.ndim(base_trials):
        raise ValueError("budget planning requires scalar base counts")
    lower = float(clopper_pearson_lower_bound(base_successes, base_trials, alpha=tail))
    if lower == 0:
        return math.inf
    ratio = lower * 2.0 ** (-bits)
    if ratio == 0:
        raise OverflowError("required budget exceeds floating-point precision")
    if ratio >= 1:
        return 1
    required = math.log(tail) / math.log1p(-ratio)
    if not math.isfinite(required) or required >= 2**53:
        raise OverflowError("required budget exceeds exact floating-point integer precision")
    candidate = max(1, math.ceil(required))

    def certifies(n: int) -> bool:
        return -math.expm1(math.log(tail) / n) <= ratio

    while not certifies(candidate):
        candidate += 1
    while candidate > 1 and certifies(candidate - 1):
        candidate -= 1
    return candidate
