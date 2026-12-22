"""Model boundary knowledge recovery as the rollout budget increases.

The recovery curve is fitted from the available 128-rollout endpoint pools.
The 256-, 512-, and 1024-rollout points are held out for validation while
empirical pass@k and recovery are computed from the complete 1024 pool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit, gammaln
from scipy.stats import beta as beta_distribution

ANALYSIS_NAME = "knowledge_recovery_scaling"
ANALYSIS_VERSION = 7
DEFAULT_DIRECTORY = Path("results/results_knowledge_recovery_scaling_1024")
DEFAULT_OUTPUT = Path(
    "results/knowledge_recovery_scaling/knowledge_recovery_scaling.json"
)
DEFAULT_BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
DEFAULT_FIT_BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_TEST_BUDGETS = (256, 512, 1024)
DEFAULT_FIT_CUTOFFS = (128,)
DEFAULT_BOOTSTRAPS = 100  # As in the paper manifest.
DEFAULT_SEED = 20_260_810
DEFAULT_WORKERS = min(6, os.cpu_count() or 1)
PARAMETER_NAMES = ("alpha", "beta", "pi_zero", "asymptote")
TRANSFORM_BOUNDS = ((-12.0, 12.0), (-12.0, 12.0), (-12.0, 12.0))
CERTIFIED_SCREEN_BUDGET = 128
CERTIFIED_BUDGETS = (128, 256, 512, 1024)
# All-facts certification does not use the fixed 128-rollout screening cohort,
# so it can be evaluated at every available prefix budget.
ALL_FACTS_CERTIFIED_BUDGETS = DEFAULT_BUDGETS
CERTIFIED_THRESHOLDS = (
    {"bits": 0, "comparison": ">"},
    {"bits": 1, "comparison": ">="},
    {"bits": 2, "comparison": ">="},
    {"bits": 3, "comparison": ">="},
)
CERTIFIED_REMOVAL_ALPHA = 0.025
CERTIFIED_REMOVAL_THRESHOLDS = (1, 2, 3)
CERTIFIED_TABLE_COUNTS = (1, 2, 4, 8, 16, 32, 64, 128)
CERTIFIED_TRAJECTORY_SCALES = (0.01, 0.1)
CERTIFIED_MAX_BUDGETS = tuple(
    math.floor(math.log(CERTIFIED_REMOVAL_ALPHA) / math.log1p(-tau))
    for tau in CERTIFIED_TRAJECTORY_SCALES
)
# These are the model-level trajectory-variance scales used by the pooled
# certified-forgetting figure.  The cutoff is the smallest practical rollout
# budget at which a success probability of ``tau`` would be seen with at least
# ``1 - CERTIFIED_REMOVAL_ALPHA`` probability.
CERTIFIED_TRAJECTORY_SIGMA = {
    "olmo_3_7b": 0.026243283680345144,
    "smollm3_3b": 0.04680005088339543,
}
CERTIFIED_TRAJECTORY_TAU = {
    model_key: 2.0 * sigma
    for model_key, sigma in CERTIFIED_TRAJECTORY_SIGMA.items()
}
CERTIFIED_TRAJECTORY_TAU["qwen3_5_35b_a3b"] = 0.02
# Rebuttal: Qwen post-trained with thinking disabled uses the same tau as the
# thinking run so the certified counts are directly comparable.
CERTIFIED_TRAJECTORY_TAU["qwen3_5_35b_a3b_nothink"] = 0.02
CERTIFIED_TRAJECTORY_BUDGETS = {
    model_key: math.floor(
        math.log(CERTIFIED_REMOVAL_ALPHA) / math.log1p(-tau)
    )
    for model_key, tau in CERTIFIED_TRAJECTORY_TAU.items()
}


DATASET_LABELS = {
    "entity_questions": "EntityQuestions",
    "simpleqa_verified": "SimpleQA Verified",
    "ikp": "IKP",
}
BOUNDARY_PAIRS = {
    "olmo_3_7b": {
        "label": "Olmo-3-7B",
        "fit_root": "results/results_olmo_checkpoints",
        "endpoints": {
            "base": "allenai__Olmo-3-1025-7B.base.json",
            "final": "allenai__Olmo-3-7B-Think.post_trained.json",
        },
    },
    "smollm3_3b": {
        "label": "SmolLM3-3B",
        "fit_root": "results/results_smollm3_checkpoints",
        "endpoints": {
            "base": "lc-4k-to-32k-step-4000.base.json",
            "final": "HuggingFaceTB__SmolLM3-3B.post_trained.json",
        },
    },
    "qwen3_5_35b_a3b": {
        "label": "Qwen3.5-35B-A3B",
        "fit_root": "results/results_knowledge_recovery_scaling_1024",
        "fit_rollout_limit": 128,
        "endpoints": {
            "base": "Qwen__Qwen3.5-35B-A3B-Base.base.json",
            "final": "Qwen__Qwen3.5-35B-A3B-Think.post_trained.json",
        },
        # Camera-ready: regenerated with --defer_reasoning_stops True, because
        # plain-text stop strings had truncated the thinking traces.
        "endpoint_roots": {
            "final": "results/results_knowledge_recovery_scaling_deferred_stops/merged_1024",
        },
    },
}
# Boundaries outside the paper's default set.  Kept separate so that modules
# iterating ``BOUNDARY_PAIRS`` (e.g. split-half validation) are unaffected.
EXTRA_BOUNDARY_PAIRS = {
    "qwen3_5_35b_a3b_nothink": {
        "label": "Qwen3.5-35B-A3B (no think)",
        "fit_root": "results/results_knowledge_recovery_scaling_1024",
        "fit_rollout_limit": 128,
        "endpoints": {
            "base": "Qwen__Qwen3.5-35B-A3B-Base.base.json",
            "final": "Qwen__Qwen3.5-35B-A3B.post_trained.json",
        },
    },
}
ALL_BOUNDARY_PAIRS = {**BOUNDARY_PAIRS, **EXTRA_BOUNDARY_PAIRS}
DEFAULT_MODELS = tuple(BOUNDARY_PAIRS)


def endpoint_path(spec: dict[str, Any], root: Path, dataset_key: str, label: str) -> Path:
    """Return an endpoint artifact path; ``endpoint_roots`` overrides ``root``."""
    endpoint_root = Path(spec.get("endpoint_roots", {}).get(label, root))
    return endpoint_root / dataset_key / spec["endpoints"][label]


@dataclass(frozen=True)
class CompactCounts:
    """Correctness counts reconstructed from one compact rollout artifact."""

    path: Path
    rollouts: int
    counts: np.ndarray
    fact_keys: tuple[str, ...]
    generation_policy: dict[str, Any]
    # Prefixes are retained when the compact file was loaded through the new
    # one-pass loader.  Keeping this optional preserves the small public
    # object used by older callers while allowing certification to reuse the
    # exact same parse.
    prefix_counts: dict[int, np.ndarray] | None = None


@dataclass(frozen=True)
class PrefixCounts:
    """Correctness counts for several nested prefixes from one result file.

    ``counts_by_budget`` contains counts for the requested prefixes only;
    every array has one entry per fact and is indexed by the fact order in the
    source artifact.  The source JSON is parsed exactly once by
    :func:`load_prefix_counts`.
    """

    path: Path
    rollouts: int
    counts_by_budget: dict[int, np.ndarray]
    fact_keys: tuple[str, ...]
    generation_policy: dict[str, Any]
    # Optional fact-by-rollout correctness matrix, ordered by ``answer_index``.
    # It is retained only when a caller needs non-prefix resampling; keeping it
    # opt-in avoids changing memory use for the existing prefix analyses.
    rollout_outcomes: np.ndarray | None = None

    def at(self, budget: int) -> CompactCounts:
        """Return the compact-count view at ``budget``."""
        try:
            counts = self.counts_by_budget[budget]
        except KeyError as error:
            raise ValueError(
                f"Prefix budget {budget} was not requested for {self.path}"
            ) from error
        return CompactCounts(
            self.path,
            budget,
            counts,
            self.fact_keys,
            self.generation_policy,
            self.counts_by_budget,
        )


@dataclass(frozen=True)
class RecoveryFit:
    """Parameters and diagnostics for one recovery-curve fit."""

    alpha: float | None
    beta: float | None
    pi_zero: float
    objective: float
    converged: bool
    boundary: str | None = None

    @property
    def asymptote(self) -> float:
        return 1.0 - self.pi_zero


def _positive_integer(value: Any, field: str, path: Path) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer in {path}")
    return value


def _fact_key(sample: dict[str, Any]) -> str:
    evaluation_keys = {"attempts", "discovered_attempt", "result", "model_answer"}
    core = {
        key: value for key, value in sample.items() if key not in evaluation_keys
    }
    return json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _checked_prefix_budgets(
    budgets: Iterable[int] | None,
    stored_rollouts: int,
    rollout_limit: int | None,
    path: Path,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    """Validate and normalize prefix requests without parsing a result file."""
    if rollout_limit is not None:
        if isinstance(rollout_limit, bool) or not isinstance(rollout_limit, int):
            raise ValueError(f"rollout_limit must be an integer in {path}")
        if rollout_limit < 1 or rollout_limit > stored_rollouts:
            raise ValueError(
                f"rollout_limit must be within 1..{stored_rollouts} in {path}"
            )
    maximum = rollout_limit if rollout_limit is not None else stored_rollouts
    if budgets is None:
        requested = tuple(range(1, maximum + 1))
    else:
        requested = tuple(budgets)
        if not requested and allow_empty:
            return requested
        if (
            not requested
            or any(isinstance(k, bool) or not isinstance(k, int) for k in requested)
            or tuple(sorted(set(requested))) != requested
            or requested[0] < 1
            or requested[-1] > maximum
        ):
            raise ValueError(
                f"prefix budgets must be unique, increasing, and within 1..{maximum}"
                f" in {path}"
            )
    return requested


def load_prefix_counts(
    path: Path,
    budgets: Iterable[int] | None = None,
    rollout_limit: int | None = None,
    include_outcomes: bool = False,
) -> PrefixCounts:
    """Load indexed correctness counts for all requested prefixes in one pass.

    Compact result files store one attempt list per fact.  Attempts can be
    physically out of order, so counts are accumulated by ``answer_index``.
    The JSON is opened and decoded once; callers that need several budgets
    should request them together rather than calling :func:`load_compact_counts`
    repeatedly.
    """
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"Top-level result is not an object in {path}")
    if payload.get("complete") is not True:
        raise ValueError(f"Result is not complete in {path}")
    if payload.get("rollout_offset", 0) not in (None, 0):
        raise ValueError(f"Expected a merged zero-offset result in {path}")
    rollouts = _positive_integer(payload.get("num_rollouts"), "num_rollouts", path)
    generation_policy = payload.get("generation_policy")
    if not isinstance(generation_policy, dict):
        raise ValueError(f"Missing generation_policy in {path}")
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"Missing compact samples in {path}")
    if not isinstance(include_outcomes, bool):
        raise ValueError("include_outcomes must be a boolean")
    requested = _checked_prefix_budgets(
        budgets, rollouts, rollout_limit, path,
        allow_empty=include_outcomes,
    )

    requested_indexes = set(requested)
    prefix_values = {budget: [] for budget in requested}
    fact_keys = []
    outcome_rows = [] if include_outcomes else None
    expected_indexes = set(range(rollouts))
    for sample_index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"Sample {sample_index} is not an object in {path}")
        attempts = sample.get("attempts")
        if not isinstance(attempts, list) or len(attempts) != rollouts:
            raise ValueError(
                f"Sample {sample_index} has {len(attempts) if isinstance(attempts, list) else 0} "
                f"attempts; expected {rollouts} in {path}"
            )
        by_index: dict[int, int] = {}
        for attempt in attempts:
            if not isinstance(attempt, dict):
                raise ValueError(f"Invalid attempt in sample {sample_index} of {path}")
            question_index = attempt.get("question_index")
            answer_index = attempt.get("answer_index")
            result = attempt.get("result")
            if question_index != 0:
                raise ValueError(
                    f"Expected one question per fact; found question_index={question_index} "
                    f"in sample {sample_index} of {path}"
                )
            if (
                isinstance(answer_index, bool)
                or not isinstance(answer_index, int)
                or answer_index not in expected_indexes
            ):
                raise ValueError(f"Invalid answer_index in sample {sample_index} of {path}")
            if answer_index in by_index:
                raise ValueError(f"Duplicate answer_index in sample {sample_index} of {path}")
            if isinstance(result, bool) or result not in (0, 1):
                raise ValueError(f"Invalid correctness result in sample {sample_index} of {path}")
            by_index[answer_index] = int(result)
        if set(by_index) != expected_indexes:
            raise ValueError(f"Incomplete rollout indexes in sample {sample_index} of {path}")
        if outcome_rows is not None:
            outcome_rows.append([by_index[index] for index in range(rollouts)])
        cumulative = 0
        for answer_index in range(rollouts):
            cumulative += by_index[answer_index]
            budget = answer_index + 1
            if budget in requested_indexes:
                prefix_values[budget].append(cumulative)
        fact_keys.append(_fact_key(sample))

    counts_by_budget = {
        budget: np.asarray(values, dtype=np.int64)
        for budget, values in prefix_values.items()
    }
    for values in counts_by_budget.values():
        values.flags.writeable = False
    rollout_outcomes = None
    if outcome_rows is not None:
        rollout_outcomes = np.asarray(outcome_rows, dtype=np.uint8)
        rollout_outcomes.flags.writeable = False
    return PrefixCounts(
        path=path,
        rollouts=rollouts,
        counts_by_budget=counts_by_budget,
        fact_keys=tuple(fact_keys),
        generation_policy=dict(generation_policy),
        rollout_outcomes=rollout_outcomes,
    )


def load_compact_counts(path: Path, rollout_limit: int | None = None) -> CompactCounts:
    """Load correctness counts, optionally selecting a prefix of a larger pool."""
    loaded = load_prefix_counts(path, rollout_limit=rollout_limit)
    selected = rollout_limit if rollout_limit is not None else loaded.rollouts
    return loaded.at(selected)


def load_boundary_pair(
    paths: tuple[Path, Path], rollout_limit: int | None = None
) -> tuple[np.ndarray, int, tuple[CompactCounts, ...]]:
    """Load aligned base/final counts for one model and dataset."""
    # Keep the historical API while routing each endpoint through the indexed
    # prefix loader.  Deduplicate paths here as well as in the higher-level
    # analysis cache: callers using this compatibility API should not decode
    # the same source file twice when the boundary endpoints intentionally
    # share it.
    prefix_cache: dict[Path, PrefixCounts] = {}
    for path in paths:
        cache_key = path.resolve()
        if cache_key not in prefix_cache:
            prefix_cache[cache_key] = load_prefix_counts(
                path, rollout_limit=rollout_limit
            )
    prefixes = tuple(prefix_cache[path.resolve()] for path in paths)
    first_prefix = prefixes[0]
    for other_prefix in prefixes[1:]:
        if other_prefix.rollouts != first_prefix.rollouts:
            raise ValueError(f"Endpoint rollout pools differ for {paths}")
        if other_prefix.fact_keys != first_prefix.fact_keys:
            raise ValueError(f"Endpoint facts are not aligned for {paths}")
    selected = rollout_limit
    if selected is None:
        selected = first_prefix.rollouts
    loaded = tuple(prefix.at(selected) for prefix in prefixes)
    first = loaded[0]
    return np.column_stack([item.counts for item in loaded]), first.rollouts, loaded


def _boundary_pair_from_cache(
    paths: tuple[Path, Path],
    cache: dict[Path, PrefixCounts],
    selected: int,
) -> tuple[np.ndarray, int, tuple[CompactCounts, ...]]:
    """Materialize one aligned pair from already parsed prefix data."""
    prefixes = tuple(cache[path.resolve()] for path in paths)
    first_prefix = prefixes[0]
    for other_prefix in prefixes[1:]:
        if other_prefix.rollouts != first_prefix.rollouts:
            raise ValueError(f"Endpoint rollout pools differ for {paths}")
        if other_prefix.fact_keys != first_prefix.fact_keys:
            raise ValueError(f"Endpoint facts are not aligned for {paths}")
    if selected < 1 or selected > first_prefix.rollouts:
        raise ValueError(f"rollout_limit must be within 1..{first_prefix.rollouts} in {paths[0]}")
    loaded = tuple(prefix.at(selected) for prefix in prefixes)
    return np.column_stack([item.counts for item in loaded]), selected, loaded


def _as_success_array(successes: Any, trials: int, name: str) -> np.ndarray:
    """Validate successes and return an integer array for CP calculations."""
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError("trials must be a positive integer")
    values = np.asarray(successes)
    if values.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if np.issubdtype(values.dtype, np.floating):
        if np.any(~np.isfinite(values)) or np.any(values != np.floor(values)):
            raise ValueError(f"{name} must contain integer successes")
    if np.any(values < 0) or np.any(values > trials):
        raise ValueError(f"{name} must be between zero and trials")
    return values.astype(np.int64, copy=False)


def _restore_scalar(values: np.ndarray, original: Any) -> float | np.ndarray:
    """Return a scalar for scalar input, otherwise retain the array shape."""
    return float(values) if np.asarray(original).ndim == 0 else values


def clopper_pearson_lower_bound(
    successes: Any, trials: int, alpha: float = 0.025
) -> float | np.ndarray:
    """Return the one-sided Clopper--Pearson lower confidence bound."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    values = _as_success_array(successes, trials, "successes")
    result = np.zeros(values.shape, dtype=float)
    nonzero = values > 0
    result[nonzero] = beta_distribution.ppf(
        alpha, values[nonzero], trials - values[nonzero] + 1
    )
    return _restore_scalar(result, successes)


def clopper_pearson_upper_bound(
    successes: Any, trials: int, alpha: float = 0.025
) -> float | np.ndarray:
    """Return the general one-sided Clopper--Pearson upper bound.

    For zero successes this is the exact closed form
    ``1 - alpha**(1 / trials)``.  Nonzero successes use
    ``BetaInv(1-alpha; successes+1, trials-successes)`` and all-successful
    observations are returned as one.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    values = _as_success_array(successes, trials, "successes")
    result = np.ones(values.shape, dtype=float)
    zero = values == 0
    result[zero] = 1.0 - alpha ** (1.0 / trials)
    middle = (values > 0) & (values < trials)
    result[middle] = beta_distribution.ppf(
        1.0 - alpha, values[middle] + 1, trials - values[middle]
    )
    return _restore_scalar(result, successes)


def minimum_zero_success_rollouts(
    base_lower_bound: float,
    bits: int,
    alpha: float = CERTIFIED_REMOVAL_ALPHA,
) -> int:
    """Return the minimum zero-success rollouts certifying ``bits`` of removal.

    The returned ``k`` is the smallest positive integer satisfying
    ``log2(base_lower_bound / (1 - alpha ** (1 / k))) >= bits``.  A closed-form
    real-valued solution supplies the initial integer candidate; the candidate
    and its predecessor are then checked using the original expression so
    floating-point rounding cannot move the boundary by one rollout.
    """
    if not math.isfinite(base_lower_bound) or not 0.0 < base_lower_bound <= 1.0:
        raise ValueError("base_lower_bound must be finite and lie in (0, 1]")
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
        raise ValueError("bits must be a positive integer")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")

    target = 2.0 ** bits
    ratio = base_lower_bound / target
    if ratio >= 1.0:
        candidate = 1
    else:
        real_solution = math.log(alpha) / math.log1p(-ratio)
        candidate = max(1, math.ceil(real_solution))

    log_alpha = math.log(alpha)

    def certifies(rollouts: int) -> bool:
        final_upper_bound = -math.expm1(log_alpha / rollouts)
        return math.log2(base_lower_bound / final_upper_bound) >= bits

    while not certifies(candidate):
        candidate += 1
    while candidate > 1 and certifies(candidate - 1):
        candidate -= 1
    return candidate


def build_certified_removal_table(
    base_rollouts: int = CERTIFIED_SCREEN_BUDGET,
    thresholds: tuple[int, ...] = CERTIFIED_REMOVAL_THRESHOLDS,
    alpha: float = CERTIFIED_REMOVAL_ALPHA,
) -> list[dict[str, Any]]:
    """Build the complete base-count-to-rollout certification lookup table."""
    if (
        isinstance(base_rollouts, bool)
        or not isinstance(base_rollouts, int)
        or base_rollouts < 1
    ):
        raise ValueError("base_rollouts must be a positive integer")
    checked_thresholds = tuple(thresholds)
    if not checked_thresholds or any(
        isinstance(threshold, bool)
        or not isinstance(threshold, int)
        or threshold < 1
        for threshold in checked_thresholds
    ):
        raise ValueError("thresholds must contain positive integers")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")

    table = []
    for base_correct in range(1, base_rollouts + 1):
        base_lower_bound = float(
            clopper_pearson_lower_bound(
                base_correct, base_rollouts, alpha=alpha
            )
        )
        row = {
            "base_correct": base_correct,
            "base_rollouts": base_rollouts,
            "base_lower_bound": base_lower_bound,
        }
        for threshold in checked_thresholds:
            row[f"k_ge_{threshold}_bit"] = minimum_zero_success_rollouts(
                base_lower_bound, threshold, alpha=alpha
            )
        table.append(row)
    return table


def render_certified_removal_table(
    table: list[dict[str, Any]],
    thresholds: tuple[int, ...] = CERTIFIED_REMOVAL_THRESHOLDS,
) -> str:
    """Render the paper's compact certified-removal table as LaTeX.

    ``build_certified_removal_table`` retains every possible base count for
    programmatic use.  The manuscript table reports only powers of two, so
    the standalone CLI output selects those rows and uses the same notation as
    ``Factual-knowledge-instability/tables/min_k.tex``.
    """
    checked_thresholds = tuple(thresholds)
    if checked_thresholds != CERTIFIED_REMOVAL_THRESHOLDS:
        raise ValueError(
            "the CLI table requires thresholds of one, two, and three bits"
        )

    rows_by_count = {int(row["base_correct"]): row for row in table}
    missing = [count for count in CERTIFIED_TABLE_COUNTS if count not in rows_by_count]
    if missing:
        raise ValueError(f"table is missing manuscript rows for base counts: {missing}")

    lines = [
        r"\begin{tabularx}{\linewidth}{",
        r"    L{0.8cm}",
        r"    C{1.5cm}",
        r"    *{3}{Y}",
        r"}",
        r"    \(C_b\)@\(128\) & $l_b$ & \(\budget_p^1\) & \(\tau=0.01\) & \(\tau=0.1\) \\",
        r"  \hline",
    ]
    for count in CERTIFIED_TABLE_COUNTS:
        row = rows_by_count[count]
        lower_bound = f"{float(row['base_lower_bound']):.2e}"
        coefficient, exponent = lower_bound.split("e")
        lower_bound_latex = (
            f"{coefficient}$\\times$10$^{{{int(exponent)}}}$"
        )
        rollouts = [row[f"k_ge_{threshold}_bit"] for threshold in checked_thresholds]
        statuses = tuple(
            "cert" if rollouts[0] <= max_budget else "not cert"
            for max_budget in CERTIFIED_MAX_BUDGETS
        )
        lines.append(
            f"  {count:<4}& {lower_bound_latex} & "
            f"{rollouts[0]:<6}& {statuses[0]:<8} & {statuses[1]} \\\\"
        )
    lines.append(r"\end{tabularx}")
    return "\n".join(lines)


def print_certified_removal_table() -> None:
    """Print the compact LaTeX table used by the manuscript."""
    print(render_certified_removal_table(build_certified_removal_table()))


def _empty_certified_forgetting(
    budgets: tuple[int, ...] = CERTIFIED_BUDGETS,
    thresholds: tuple[dict[str, Any], ...] = CERTIFIED_THRESHOLDS,
    reason: str = "The source pool has fewer than 128 rollouts",
) -> dict[str, Any]:
    """Build an explicit unavailable/empty certification object."""
    return {
        "screen_budget": CERTIFIED_SCREEN_BUDGET,
        "screen_size": 0,
        "budgets": list(budgets),
        "thresholds": [dict(threshold) for threshold in thresholds],
        "records": [
            {
                "budget": budget,
                "thresholds": [
                    {
                        **threshold,
                        "count": 0,
                        "screened_fraction": 0.0,
                        "all_fact_fraction": 0.0,
                    }
                    for threshold in thresholds
                ],
                "mean_positive_bits": None,
                "median_positive_bits": None,
            }
            for budget in budgets
        ],
        "confidence": {
            "level": 0.95,
            "coverage": 0.95,
            "joint": 0.95,
            "endpoint_alpha": 0.025,
            "base_lower_alpha": 0.025,
            "post_upper_alpha": 0.025,
            "pointwise": True,
            "per_fact_budget": True,
            "simultaneous_across_facts_or_budgets": False,
            "adaptive_stopping": False,
            "description": (
                "Pointwise per-fact/per-budget joint 95% bounds, with 0.025 "
                "allocated to each endpoint; this is not a simultaneous bound "
                "across facts or budgets and is not an adaptive stopping rule."
            ),
        },
        "available": False,
        "unavailable_reason": reason,
    }


def certified_forgetting_summary(
    base_counts: Any,
    post_prefix_counts: dict[int, Any],
    facts: int | None = None,
    screen_budget: int = CERTIFIED_SCREEN_BUDGET,
    budgets: tuple[int, ...] = CERTIFIED_BUDGETS,
    thresholds: tuple[dict[str, Any], ...] = CERTIFIED_THRESHOLDS,
) -> dict[str, Any]:
    """Summarize fixed-screen Clopper--Pearson forgetting certifications.

    The screen is defined once from the first ``screen_budget`` nested
    rollouts: base has at least one success and post has zero.  Its denominator
    therefore remains fixed at every later budget.  Prefix counts must be
    computed from the actual nested rollout order, not from resampling.
    """
    if screen_budget != CERTIFIED_SCREEN_BUDGET:
        raise ValueError("certified forgetting requires a 128-rollout screen")
    checked_budgets = tuple(budgets)
    if not checked_budgets or any(
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
        for budget in checked_budgets
    ) or tuple(sorted(set(checked_budgets))) != checked_budgets:
        raise ValueError("certified budgets must be unique, increasing positive integers")
    if checked_budgets[0] < screen_budget:
        raise ValueError("certified budgets must be at least the 128-rollout screen")
    checked_thresholds = []
    for threshold in thresholds:
        if not isinstance(threshold, dict):
            raise ValueError("certified thresholds must be objects")
        bits = threshold.get("bits")
        comparison = threshold.get("comparison")
        if (
            isinstance(bits, bool)
            or not isinstance(bits, int)
            or not isinstance(comparison, str)
        ):
            raise ValueError(
                "certified thresholds must contain integer bits and a comparison"
            )
        checked_thresholds.append({"bits": bits, "comparison": comparison})
    checked_thresholds = tuple(checked_thresholds)
    if not checked_thresholds:
        raise ValueError("certified thresholds must be non-empty")
    base = np.asarray(base_counts)
    if base.ndim != 1 or base.size == 0:
        raise ValueError("base_counts must be a non-empty vector")
    if facts is None:
        facts = int(base.size)
    if facts != base.size or facts < 1:
        raise ValueError("facts must match base_counts length")

    # A small fixture or an old endpoint pool may not support the prescribed
    # screen/budget grid.  Report that explicitly and never reinterpret a
    # smaller pool as a 128-rollout screen.
    if screen_budget not in post_prefix_counts:
        return _empty_certified_forgetting(
            checked_budgets, checked_thresholds,
            "The post source pool does not contain a 128-rollout prefix",
        )
    base = _as_success_array(base, screen_budget, "base_counts")
    post128 = _as_success_array(
        post_prefix_counts[screen_budget], screen_budget, "post screen counts"
    )
    if post128.shape != base.shape:
        raise ValueError("base_counts and post screen counts are not aligned")
    missing = [budget for budget in checked_budgets if budget not in post_prefix_counts]
    if missing:
        return _empty_certified_forgetting(
            checked_budgets, checked_thresholds,
            "The source pool does not contain every prescribed certification budget",
        )
    post_arrays: dict[int, np.ndarray] = {}
    previous_budget = screen_budget
    previous = post128
    for budget in checked_budgets:
        post = _as_success_array(
            post_prefix_counts[budget], budget, f"post counts at budget {budget}"
        )
        if post.shape != base.shape:
            raise ValueError(f"post counts at budget {budget} are not aligned")
        if np.any(post < 0) or np.any(post > budget):
            raise ValueError(f"post counts at budget {budget} fall outside the pool")
        increment = post - previous
        if np.any(increment < 0) or np.any(increment > budget - previous_budget):
            raise ValueError(
                "post prefix counts must be nested with at most one success per rollout"
            )
        post_arrays[budget] = post
        previous, previous_budget = post, budget

    screen = (base >= 1) & (post128 == 0)
    screen_size = int(np.sum(screen))
    # Restrict the ratio calculation to S_128.  In particular, do not divide
    # by an upper bound for base-zero facts, which are excluded by design and
    # would otherwise produce avoidable divide-by-zero warnings.
    base_lower = np.asarray(clopper_pearson_lower_bound(
        base[screen], screen_budget, alpha=0.025
    )) if screen_size else np.empty(0, dtype=float)
    records = []
    for budget in checked_budgets:
        post = post_arrays[budget]
        post_upper = np.asarray(clopper_pearson_upper_bound(
            post[screen], budget, alpha=0.025
        )) if screen_size else np.empty(0, dtype=float)
        screened_bits = np.log2(base_lower / post_upper) if screen_size else np.empty(0)
        positive = screened_bits[np.isfinite(screened_bits) & (screened_bits > 0)]
        threshold_records = []
        for threshold in checked_thresholds:
            threshold_bits = threshold["bits"]
            comparison = threshold["comparison"]
            if comparison == ">":
                selected = screened_bits > threshold_bits
            elif comparison == ">=":
                selected = screened_bits >= threshold_bits
            else:
                raise ValueError(f"Unsupported certified threshold comparison {comparison!r}")
            count = int(np.sum(selected))
            threshold_records.append({
                "bits": threshold_bits,
                "comparison": comparison,
                "count": count,
                "screened_fraction": count / screen_size if screen_size else 0.0,
                "all_fact_fraction": count / facts,
            })
        records.append({
            "budget": budget,
            "thresholds": threshold_records,
            "mean_positive_bits": float(np.mean(positive)) if positive.size else None,
            "median_positive_bits": float(np.median(positive)) if positive.size else None,
        })
    result = {
        "screen_budget": screen_budget,
        "screen_size": screen_size,
        "budgets": list(checked_budgets),
        "thresholds": [dict(threshold) for threshold in checked_thresholds],
        "records": records,
        "confidence": {
            "level": 0.95,
            "coverage": 0.95,
            "joint": 0.95,
            "endpoint_alpha": 0.025,
            "base_lower_alpha": 0.025,
            "post_upper_alpha": 0.025,
            "pointwise": True,
            "per_fact_budget": True,
            "simultaneous_across_facts_or_budgets": False,
            "adaptive_stopping": False,
            "description": (
                "Pointwise per-fact/per-budget joint 95% bounds, with 0.025 "
                "allocated to each endpoint; this is not a simultaneous bound "
                "across facts or budgets and is not an adaptive stopping rule."
            ),
        },
        "available": True,
    }
    return result


def _empty_all_fact_certified_forgetting(
    facts: int,
    budgets: tuple[int, ...] = ALL_FACTS_CERTIFIED_BUDGETS,
    thresholds: tuple[dict[str, Any], ...] = CERTIFIED_THRESHOLDS,
    reason: str = "The source pool does not contain every prescribed budget",
) -> dict[str, Any]:
    """Build an explicit unavailable all-facts certification object."""
    return {
        "facts": facts,
        "budgets": list(budgets),
        "thresholds": [dict(threshold) for threshold in thresholds],
        "records": [
            {
                "budget": budget,
                "thresholds": [
                    {**threshold, "count": 0, "fraction": 0.0}
                    for threshold in thresholds
                ],
                "binary_forgetting": {"count": 0, "fraction": 0.0},
                "mean_positive_bits": None,
                "median_positive_bits": None,
            }
            for budget in budgets
        ],
        "binary_definition": {
            "base": "at least one correct response in the matched prefix",
            "final": "zero correct responses in the matched prefix",
        },
        "confidence": {
            "level": 0.95,
            "coverage": 0.95,
            "joint": 0.95,
            "endpoint_alpha": 0.025,
            "base_lower_alpha": 0.025,
            "post_upper_alpha": 0.025,
            "pointwise": True,
            "per_fact_budget": True,
            "simultaneous_across_facts_or_budgets": False,
            "adaptive_stopping": False,
            "description": (
                "Pointwise per-fact/per-budget joint 95% bounds from matched "
                "base and final prefixes, with 0.025 allocated to each endpoint; "
                "this is not a simultaneous bound across facts or budgets."
            ),
        },
        "available": False,
        "unavailable_reason": reason,
    }


def certified_forgetting_all_facts_summary(
    base_prefix_counts: dict[int, Any],
    post_prefix_counts: dict[int, Any],
    facts: int | None = None,
    budgets: tuple[int, ...] = ALL_FACTS_CERTIFIED_BUDGETS,
    thresholds: tuple[dict[str, Any], ...] = CERTIFIED_THRESHOLDS,
    trajectory_budget: int | None = None,
    trajectory_tau: float | None = None,
) -> dict[str, Any]:
    """Summarize matched-budget certified loss and binary forgetting for all facts.

    If ``trajectory_budget`` is supplied, also emit a trajectory-adjusted
    series.  A fact is removed from that series once it has zero final-model
    successes at the cutoff and obtains its first final success after the
    cutoff.  This treats a late reappearance as sampling evidence against a
    persistent-loss interpretation.
    """
    if facts is not None and (
        isinstance(facts, bool) or not isinstance(facts, int) or facts < 1
    ):
        raise ValueError("facts must be a positive integer")
    checked_budgets = tuple(budgets)
    if not checked_budgets or any(
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
        for budget in checked_budgets
    ) or tuple(sorted(set(checked_budgets))) != checked_budgets:
        raise ValueError("certified budgets must be unique, increasing positive integers")

    checked_thresholds = []
    for threshold in thresholds:
        if not isinstance(threshold, dict):
            raise ValueError("certified thresholds must be objects")
        bits = threshold.get("bits")
        comparison = threshold.get("comparison")
        if (
            isinstance(bits, bool)
            or not isinstance(bits, int)
            or comparison not in (">", ">=")
        ):
            raise ValueError(
                "certified thresholds must contain integer bits and a supported comparison"
            )
        checked_thresholds.append({"bits": bits, "comparison": comparison})
    checked_thresholds = tuple(checked_thresholds)
    if not checked_thresholds:
        raise ValueError("certified thresholds must be non-empty")
    if trajectory_budget is not None and (
        isinstance(trajectory_budget, bool)
        or not isinstance(trajectory_budget, int)
        or trajectory_budget < 1
    ):
        raise ValueError("trajectory_budget must be a positive integer")
    if trajectory_tau is not None and (
        not isinstance(trajectory_tau, (int, float))
        or isinstance(trajectory_tau, bool)
        or not 0.0 < float(trajectory_tau) < 1.0
    ):
        raise ValueError("trajectory_tau must lie strictly between zero and one")

    first_counts = next(iter(base_prefix_counts.values()), None)
    if first_counts is None:
        if facts is None:
            raise ValueError("facts must be a positive integer when prefix counts are empty")
    else:
        first = np.asarray(first_counts)
        if first.ndim != 1 or first.size == 0:
            raise ValueError("prefix counts must be non-empty vectors")
        if facts is None:
            facts = int(first.size)
        if facts != first.size:
            raise ValueError("facts must match prefix-count length")
    assert facts is not None

    missing = [
        budget for budget in checked_budgets
        if budget not in base_prefix_counts or budget not in post_prefix_counts
    ]
    if missing:
        return _empty_all_fact_certified_forgetting(
            facts,
            checked_budgets,
            checked_thresholds,
            "The source pool does not contain every prescribed matched budget",
        )

    base_arrays: dict[int, np.ndarray] = {}
    post_arrays: dict[int, np.ndarray] = {}
    previous_budget: int | None = None
    previous_base: np.ndarray | None = None
    previous_post: np.ndarray | None = None
    for budget in checked_budgets:
        base = _as_success_array(
            base_prefix_counts[budget], budget, f"base counts at budget {budget}"
        )
        post = _as_success_array(
            post_prefix_counts[budget], budget, f"post counts at budget {budget}"
        )
        if base.ndim != 1 or base.size != facts or post.shape != base.shape:
            raise ValueError(f"base and post counts at budget {budget} are not aligned")
        if previous_budget is not None:
            maximum_increment = budget - previous_budget
            assert previous_base is not None and previous_post is not None
            if (
                np.any(base < previous_base)
                or np.any(base - previous_base > maximum_increment)
                or np.any(post < previous_post)
                or np.any(post - previous_post > maximum_increment)
            ):
                raise ValueError(
                    "base and post prefix counts must be nested with at most one "
                    "success per rollout"
                )
        base_arrays[budget] = base
        post_arrays[budget] = post
        previous_budget = budget
        previous_base = base
        previous_post = post

    records = []
    certified_one_bit_masks: dict[int, np.ndarray] = {}
    for budget in checked_budgets:
        base = base_arrays[budget]
        post = post_arrays[budget]
        base_lower = np.asarray(
            clopper_pearson_lower_bound(base, budget, alpha=0.025)
        )
        post_upper = np.asarray(
            clopper_pearson_upper_bound(post, budget, alpha=0.025)
        )
        certified_bits = np.full(base.shape, -np.inf, dtype=float)
        positive_base = base_lower > 0.0
        certified_bits[positive_base] = np.log2(
            base_lower[positive_base] / post_upper[positive_base]
        )
        positive = certified_bits[
            np.isfinite(certified_bits) & (certified_bits > 0.0)
        ]
        threshold_records = []
        for threshold in checked_thresholds:
            bits = threshold["bits"]
            comparison = threshold["comparison"]
            selected = certified_bits > bits if comparison == ">" else certified_bits >= bits
            count = int(np.sum(selected))
            threshold_records.append({
                "bits": bits,
                "comparison": comparison,
                "count": count,
                "fraction": count / facts,
            })
        certified_one_bit_masks[budget] = certified_bits >= 1
        binary_count = int(np.sum((base >= 1) & (post == 0)))
        records.append({
            "budget": budget,
            "thresholds": threshold_records,
            "binary_forgetting": {
                "count": binary_count,
                "fraction": binary_count / facts,
            },
            "mean_positive_bits": float(np.mean(positive)) if positive.size else None,
            "median_positive_bits": float(np.median(positive)) if positive.size else None,
        })

    result = _empty_all_fact_certified_forgetting(
        facts, checked_budgets, checked_thresholds
    )
    result["records"] = records
    if trajectory_budget is not None:
        if (
            trajectory_budget not in base_prefix_counts
            or trajectory_budget not in post_prefix_counts
        ):
            raise ValueError(
                "trajectory_budget must be available in both prefix-count mappings"
            )
        post_at_cutoff = _as_success_array(
            post_prefix_counts[trajectory_budget],
            trajectory_budget,
            f"post counts at trajectory budget {trajectory_budget}",
        )
        if post_at_cutoff.size != facts:
            raise ValueError("trajectory cutoff counts are not aligned with facts")
        adjusted_records = []
        for budget in checked_budgets:
            late_reappearance = np.zeros(facts, dtype=bool)
            if budget > trajectory_budget:
                post = post_arrays[budget]
                late_reappearance = (post_at_cutoff == 0) & (post > 0)
            excluded_mask = certified_one_bit_masks[budget] & late_reappearance
            adjusted_mask = certified_one_bit_masks[budget] & ~late_reappearance
            adjusted_count = int(np.sum(adjusted_mask))
            adjusted_records.append({
                "budget": budget,
                "count": adjusted_count,
                "fraction": adjusted_count / facts,
                "excluded_late_reappearance_count": int(np.sum(excluded_mask)),
                "late_reappearance_count": int(np.sum(late_reappearance)),
            })
        result["trajectory_variance_adjusted"] = {
            "trajectory_budget": trajectory_budget,
            "trajectory_tau": (
                float(trajectory_tau) if trajectory_tau is not None else None
            ),
            "criterion": (
                "Exclude facts with zero final successes at the trajectory cutoff "
                "that first reappear in a later prefix."
            ),
            "records": adjusted_records,
        }
    result["available"] = True
    result.pop("unavailable_reason")
    return result


def certified_forgetting_multiplier_summary(
    base_prefix_counts: dict[int, Any],
    post_prefix_counts: dict[int, Any],
    facts: int | None = None,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    thresholds: tuple[dict[str, Any], ...] = CERTIFIED_THRESHOLDS,
) -> dict[str, Any]:
    """Average certified-forgetting rates across baselines by ``K / b``.

    For each baseline budget ``b``, the screened cohort is defined by at least
    one base success and no post-trained success in the first ``b`` rollouts.
    Every eligible baseline contributes equally to the mean and population
    standard deviation at its exact target-to-baseline multiplier.
    """
    checked_budgets = tuple(budgets)
    if not checked_budgets or any(
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
        for budget in checked_budgets
    ) or tuple(sorted(set(checked_budgets))) != checked_budgets:
        raise ValueError("certified budgets must be unique, increasing positive integers")
    if any(budget not in base_prefix_counts for budget in checked_budgets):
        raise ValueError("base prefix counts must contain every certified budget")
    if any(budget not in post_prefix_counts for budget in checked_budgets):
        raise ValueError("post prefix counts must contain every certified budget")

    checked_thresholds = tuple(dict(threshold) for threshold in thresholds)
    if not checked_thresholds:
        raise ValueError("certified thresholds must be non-empty")
    for threshold in checked_thresholds:
        if (
            isinstance(threshold.get("bits"), bool)
            or not isinstance(threshold.get("bits"), int)
            or threshold.get("comparison") not in (">", ">=")
        ):
            raise ValueError("invalid certified threshold")

    base_arrays = {
        budget: _as_success_array(
            base_prefix_counts[budget], budget, f"base counts at budget {budget}"
        )
        for budget in checked_budgets
    }
    post_arrays = {
        budget: _as_success_array(
            post_prefix_counts[budget], budget, f"post counts at budget {budget}"
        )
        for budget in checked_budgets
    }
    first = base_arrays[checked_budgets[0]]
    if first.ndim != 1 or first.size == 0:
        raise ValueError("prefix counts must be non-empty vectors")
    if facts is None:
        facts = int(first.size)
    if facts != first.size:
        raise ValueError("facts must match prefix-count length")
    if any(values.shape != first.shape for values in (*base_arrays.values(), *post_arrays.values())):
        raise ValueError("base and post prefix counts must be aligned")

    values_by_multiplier: dict[int, dict[int, list[float]]] = {}
    screen_sizes_by_multiplier: dict[int, list[int]] = {}
    for baseline in checked_budgets:
        screen = (base_arrays[baseline] >= 1) & (post_arrays[baseline] == 0)
        screen_size = int(np.sum(screen))
        base_lower = np.asarray(clopper_pearson_lower_bound(
            base_arrays[baseline][screen], baseline, alpha=0.025
        )) if screen_size else np.empty(0, dtype=float)
        for target in checked_budgets:
            if target < baseline or target % baseline:
                continue
            multiplier = target // baseline
            post_upper = np.asarray(clopper_pearson_upper_bound(
                post_arrays[target][screen], target, alpha=0.025
            )) if screen_size else np.empty(0, dtype=float)
            bits_values = (
                np.log2(base_lower / post_upper) if screen_size else np.empty(0)
            )
            multiplier_values = values_by_multiplier.setdefault(multiplier, {})
            screen_sizes_by_multiplier.setdefault(multiplier, []).append(screen_size)
            for threshold in checked_thresholds:
                bits = threshold["bits"]
                comparison = threshold["comparison"]
                selected = bits_values > bits if comparison == ">" else bits_values >= bits
                fraction = float(np.mean(selected)) if screen_size else 0.0
                multiplier_values.setdefault(bits, []).append(fraction)

    multiplier_records = []
    for multiplier in sorted(values_by_multiplier):
        multiplier_records.append({
            "multiplier": multiplier,
            "baselines": len(screen_sizes_by_multiplier[multiplier]),
            "screen_sizes": screen_sizes_by_multiplier[multiplier],
            "thresholds": [
                {
                    **threshold,
                    "mean": float(np.mean(values_by_multiplier[multiplier][threshold["bits"]])),
                    "std": float(np.std(values_by_multiplier[multiplier][threshold["bits"]], ddof=0)),
                }
                for threshold in checked_thresholds
            ],
        })
    return {
        "budgets": list(checked_budgets),
        "thresholds": [dict(threshold) for threshold in checked_thresholds],
        "multiplier_records": multiplier_records,
        "aggregation": "unweighted mean and population standard deviation across eligible baselines",
        "confidence": {
            "joint": 0.95,
            "endpoint_alpha": 0.025,
            "pointwise": True,
            "simultaneous_across_facts_or_budgets": False,
        },
    }


def _stable_seed(seed: int, *parts: object) -> int:
    label = "\0".join((str(seed), *(str(part) for part in parts)))
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _validate_budgets(budgets: Iterable[int], samples: int) -> tuple[int, ...]:
    result = tuple(budgets)
    if not result or any(isinstance(k, bool) or not isinstance(k, int) for k in result):
        raise ValueError("budgets must be non-empty integers")
    if tuple(sorted(set(result))) != result or result[0] < 1 or result[-1] > samples:
        raise ValueError(f"budgets must be unique, increasing, and within 1..{samples}")
    return result


def finite_failure_probability(
    counts: np.ndarray, samples: int, budget: int
) -> np.ndarray:
    """Return the exact chance a uniform ``budget`` subset has no successes."""
    values = np.asarray(counts, dtype=np.int64)
    if budget < 1 or budget > samples:
        raise ValueError(f"budget must be within 1..{samples}")
    if np.any(values < 0) or np.any(values > samples):
        raise ValueError("counts fall outside the available samples")
    return _finite_failure_table(samples, budget)[values]


@lru_cache(maxsize=None)
def _finite_failure_table(samples: int, budget: int) -> np.ndarray:
    """Cache failure probabilities for every possible correct count."""
    denominator = math.comb(samples, budget)
    table = np.asarray([
        math.comb(samples - count, budget) / denominator
        if samples - count >= budget else 0.0
        for count in range(samples + 1)
    ])
    table.flags.writeable = False
    return table


def per_fact_pass_at_k(
    counts: np.ndarray, samples: int, budgets: tuple[int, ...]
) -> np.ndarray:
    """Return exact finite-sample pass@k values for each fact and budget."""
    checked = _validate_budgets(budgets, samples)
    return np.column_stack([
        1.0 - finite_failure_probability(counts, samples, budget)
        for budget in checked
    ])


def recovery_curve(fit: RecoveryFit, budgets: np.ndarray | tuple[int, ...]) -> np.ndarray:
    """Evaluate the zero-inflated beta recovery curve."""
    ks = np.asarray(budgets, dtype=float)
    if fit.boundary == "all_zero":
        return np.zeros_like(ks)
    if fit.boundary == "all_correct":
        return np.ones_like(ks)
    if fit.alpha is None or fit.beta is None:
        raise ValueError("Non-boundary fit is missing alpha or beta")
    failures = np.exp(betaln(fit.alpha, fit.beta + ks) - betaln(fit.alpha, fit.beta))
    return fit.asymptote * (1.0 - failures)


def _parameters_from_transform(values: np.ndarray) -> RecoveryFit:
    return RecoveryFit(
        alpha=float(np.exp(values[0])),
        beta=float(np.exp(values[1])),
        pi_zero=float(expit(values[2])),
        objective=math.nan,
        converged=False,
    )


def _transform_from_fit(fit: RecoveryFit) -> np.ndarray | None:
    if fit.alpha is None or fit.beta is None or fit.pi_zero in (0.0, 1.0):
        return None
    return np.asarray([
        math.log(fit.alpha),
        math.log(fit.beta),
        math.log(fit.pi_zero / (1.0 - fit.pi_zero)),
    ])


def _start_points(zero_fraction: float) -> tuple[np.ndarray, ...]:
    pi_values = (0.01, max(0.01, min(0.95, zero_fraction / 2)), 0.5)
    shapes = ((0.25, 4.0), (1.0, 1.0), (2.0, 8.0))
    starts = []
    for (alpha, beta), pi_zero in zip(shapes, pi_values):
        logit = math.log(pi_zero / (1.0 - pi_zero))
        starts.append(np.asarray([math.log(alpha), math.log(beta), logit]))
    return tuple(starts)


def _choose_optimization(
    objective: Any, starts: tuple[np.ndarray, ...]
) -> Any:
    attempts = [
        minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=TRANSFORM_BOUNDS,
            options={
                "maxiter": 10_000,
                "maxls": 100,
                "ftol": 1e-15,
                "gtol": 1e-12,
            },
        )
        for start in starts
    ]
    successful = [
        attempt for attempt in attempts
        if attempt.success and np.isfinite(attempt.fun)
    ]
    if not successful:
        raise RuntimeError("All recovery-model optimizer starts failed")
    return min(successful, key=lambda attempt: float(attempt.fun))


def fit_zero_inflated_beta_binomial(
    counts: np.ndarray,
    samples: int,
    initial: RecoveryFit | None = None,
) -> RecoveryFit:
    """Fit a zero-inflated beta-binomial model by maximum likelihood."""
    values = np.asarray(counts, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("counts must be a non-empty vector")
    if np.any(values < 0) or np.any(values > samples):
        raise ValueError("counts fall outside the available samples")
    if np.all(values == 0):
        return RecoveryFit(None, None, 1.0, 0.0, True, "all_zero")
    if np.all(values == samples):
        return RecoveryFit(None, None, 0.0, 0.0, True, "all_correct")

    histogram = np.bincount(values, minlength=samples + 1).astype(float)
    support = np.flatnonzero(histogram).astype(np.int64)
    frequencies = histogram[support]
    log_combinations = (
        gammaln(samples + 1)
        - gammaln(support + 1)
        - gammaln(samples - support + 1)
    )
    zero_support = support == 0

    def objective(transformed: np.ndarray) -> float:
        candidate = _parameters_from_transform(transformed)
        assert candidate.alpha is not None and candidate.beta is not None
        log_beta_binomial = (
            log_combinations
            + betaln(support + candidate.alpha, samples - support + candidate.beta)
            - betaln(candidate.alpha, candidate.beta)
        )
        log_nonzero_component = math.log1p(-candidate.pi_zero) + log_beta_binomial
        log_probabilities = log_nonzero_component.copy()
        log_probabilities[zero_support] = np.logaddexp(
            math.log(candidate.pi_zero), log_nonzero_component[zero_support]
        )
        return -float(np.sum(frequencies * log_probabilities))

    transformed_initial = _transform_from_fit(initial) if initial is not None else None
    starts = (
        (transformed_initial,)
        if transformed_initial is not None
        else _start_points(float(histogram[0] / values.size))
    )
    try:
        best = _choose_optimization(objective, starts)
    except RuntimeError:
        if transformed_initial is None:
            raise
        best = _choose_optimization(
            objective, _start_points(float(histogram[0] / values.size))
        )
    fitted = _parameters_from_transform(best.x)
    return RecoveryFit(
        fitted.alpha,
        fitted.beta,
        fitted.pi_zero,
        float(best.fun),
        bool(best.success),
    )


def fit_recovery_curve(
    budgets: tuple[int, ...],
    values: np.ndarray,
    initial: RecoveryFit | None = None,
) -> RecoveryFit:
    """Fit the recovery equation to aggregate curve points through a cutoff."""
    ks = np.asarray(budgets, dtype=float)
    observed = np.asarray(values, dtype=float)
    if ks.ndim != 1 or observed.shape != ks.shape or ks.size < 4:
        raise ValueError("curve fits need at least four matching budget/value points")
    if np.all(observed <= 1e-15):
        return RecoveryFit(None, None, 1.0, 0.0, True, "all_zero")
    if np.all(observed >= 1.0 - 1e-15):
        return RecoveryFit(None, None, 0.0, 0.0, True, "all_correct")

    def objective(transformed: np.ndarray) -> float:
        candidate = _parameters_from_transform(transformed)
        residuals = recovery_curve(candidate, ks) - observed
        return float(np.mean(np.square(residuals)))

    transformed_initial = _transform_from_fit(initial) if initial is not None else None
    starts = (
        (transformed_initial,)
        if transformed_initial is not None
        else _start_points(max(0.01, 1.0 - observed[-1]))
    )
    try:
        best = _choose_optimization(objective, starts)
    except RuntimeError:
        if transformed_initial is None:
            raise
        best = _choose_optimization(
            objective, _start_points(max(0.01, 1.0 - observed[-1]))
        )
    fitted = _parameters_from_transform(best.x)
    return RecoveryFit(
        fitted.alpha,
        fitted.beta,
        fitted.pi_zero,
        float(best.fun),
        bool(best.success),
    )


def nested_forgetting_recovery(
    left_counts: np.ndarray,
    right_counts: np.ndarray,
    samples: int,
    budgets: tuple[int, ...],
) -> list[dict[str, float | int]]:
    """Measure recovery of apparent forgetting under nested larger samples."""
    if left_counts.shape != right_counts.shape or left_counts.ndim != 1:
        raise ValueError("left_counts and right_counts must be matching vectors")
    failure_left = {
        budget: finite_failure_probability(left_counts, samples, budget)
        for budget in budgets
    }
    failure_right = {
        budget: finite_failure_probability(right_counts, samples, budget)
        for budget in budgets
    }
    records = []
    for baseline in budgets:
        apparent = (1.0 - failure_left[baseline]) * failure_right[baseline]
        event_mass = float(np.sum(apparent))
        for target in budgets:
            if target < baseline:
                continue
            recovered_mass = float(np.sum(
                (1.0 - failure_left[baseline])
                * (failure_right[baseline] - failure_right[target])
            ))
            records.append({
                "baseline_budget": baseline,
                "target_budget": target,
                "apparent_forgetting_mass": event_mass,
                "recovered_mass": recovered_mass,
                "recovered_fraction": recovered_mass / event_mass if event_mass else 0.0,
            })
    return records


def _fit_payload(fit: RecoveryFit) -> dict[str, Any]:
    return {
        "alpha": fit.alpha,
        "beta": fit.beta,
        "pi_zero": fit.pi_zero,
        "asymptote": fit.asymptote,
        "objective": fit.objective,
        "converged": fit.converged,
        "boundary": fit.boundary,
    }


def _interval(values: np.ndarray) -> list[float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [None, None]
    return [float(value) for value in np.quantile(finite, (0.025, 0.975))]


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _fit_parameter_vector(fit: RecoveryFit) -> np.ndarray:
    return np.asarray([
        fit.alpha if fit.alpha is not None else math.nan,
        fit.beta if fit.beta is not None else math.nan,
        fit.pi_zero,
        fit.asymptote,
    ])


def _validation_records(
    fit_empirical: np.ndarray,
    fit_budgets: tuple[int, ...],
    fit_cutoffs: tuple[int, ...],
    test_empirical: np.ndarray,
    test_budgets: tuple[int, ...],
    initial_fits: dict[int, RecoveryFit] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, RecoveryFit]]:
    records = []
    fits = {}
    for cutoff in fit_cutoffs:
        indices = [index for index, budget in enumerate(fit_budgets) if budget <= cutoff]
        cutoff_budgets = tuple(fit_budgets[index] for index in indices)
        fit = fit_recovery_curve(
            cutoff_budgets,
            fit_empirical[indices],
            initial_fits.get(cutoff) if initial_fits is not None else None,
        )
        fits[cutoff] = fit
        for target_index, target in enumerate(test_budgets):
            if target <= cutoff:
                continue
            predicted = float(recovery_curve(fit, (target,))[0])
            observed = float(test_empirical[target_index])
            flat = float(fit_empirical[indices[-1]])
            records.append({
                "fit_cutoff": cutoff,
                "target_budget": target,
                "observed": observed,
                "predicted": predicted,
                "error": predicted - observed,
                "absolute_error": abs(predicted - observed),
                "flat_prediction": flat,
                "flat_absolute_error": abs(flat - observed),
            })
    return records, fits


def _bootstrap_group(
    fit_counts: np.ndarray,
    fit_samples: int,
    fit_budgets: tuple[int, ...],
    test_counts: np.ndarray,
    test_samples: int,
    budgets: tuple[int, ...],
    test_budgets: tuple[int, ...],
    fit_cutoffs: tuple[int, ...],
    bootstraps: int,
    rng: np.random.Generator,
    point_full_fits: list[RecoveryFit],
    point_validation_fits: list[dict[int, RecoveryFit]],
) -> dict[str, np.ndarray]:
    facts, checkpoints = fit_counts.shape
    budget_count = len(budgets)
    validation_keys = tuple(
        (cutoff, target)
        for cutoff in fit_cutoffs
        for target in test_budgets
        if target > cutoff
    )
    recovery_keys = tuple(
        (baseline, target)
        for baseline in budgets
        for target in budgets
        if target >= baseline
    )
    test_indices = tuple(budgets.index(target) for target in test_budgets)
    empirical_samples = np.empty((bootstraps, checkpoints, budget_count))
    parameter_samples = np.full(
        (bootstraps, checkpoints, len(PARAMETER_NAMES)), math.nan
    )
    validation_errors = np.full(
        (bootstraps, checkpoints, len(validation_keys), 2), math.nan
    )
    recovery_samples = np.empty(
        (bootstraps, checkpoints - 1, len(recovery_keys), 3)
    )

    for replicate in range(bootstraps):
        indices = rng.integers(0, facts, size=facts)
        fit_sampled = fit_counts[indices]
        test_sampled = test_counts[indices]
        for checkpoint in range(checkpoints):
            empirical = np.mean(
                per_fact_pass_at_k(test_sampled[:, checkpoint], test_samples, budgets), axis=0
            )
            fit_empirical = np.mean(
                per_fact_pass_at_k(fit_sampled[:, checkpoint], fit_samples, fit_budgets),
                axis=0,
            )
            empirical_samples[replicate, checkpoint] = empirical
            try:
                parameter_samples[replicate, checkpoint] = _fit_parameter_vector(
                    fit_zero_inflated_beta_binomial(
                        fit_sampled[:, checkpoint], fit_samples, point_full_fits[checkpoint]
                    )
                )
            except RuntimeError:
                pass
            try:
                records, _ = _validation_records(
                    fit_empirical,
                    fit_budgets,
                    fit_cutoffs,
                    empirical[list(test_indices)],
                    test_budgets,
                    point_validation_fits[checkpoint],
                )
            except RuntimeError:
                continue
            lookup = {
                (record["fit_cutoff"], record["target_budget"]): record
                for record in records
            }
            for key_index, key in enumerate(validation_keys):
                record = lookup[key]
                validation_errors[replicate, checkpoint, key_index] = (
                    record["error"], record["flat_absolute_error"]
                )
        for pair in range(checkpoints - 1):
            records = nested_forgetting_recovery(
                test_sampled[:, pair], test_sampled[:, pair + 1], test_samples, budgets
            )
            lookup = {
                (record["baseline_budget"], record["target_budget"]): record
                for record in records
            }
            for key_index, key in enumerate(recovery_keys):
                record = lookup[key]
                recovery_samples[replicate, pair, key_index] = (
                    record["apparent_forgetting_mass"],
                    record["recovered_mass"],
                    record["recovered_fraction"],
                )
    return {
        "empirical": empirical_samples,
        "parameters": parameter_samples,
        "validation": validation_errors,
        "validation_keys": np.asarray(validation_keys),
        "recovery": recovery_samples,
        "recovery_keys": np.asarray(recovery_keys),
    }


def analyze_group(
    model_key: str,
    model_label: str,
    dataset_key: str,
    dataset_label: str,
    fit_endpoint_paths: tuple[Path, Path],
    test_endpoint_paths: tuple[Path, Path],
    labels: tuple[str, ...],
    budgets: tuple[int, ...],
    fit_budgets: tuple[int, ...],
    test_budgets: tuple[int, ...],
    fit_cutoffs: tuple[int, ...],
    bootstraps: int,
    seed: int,
    fit_rollout_limit: int | None = None,
    preloaded_fit: tuple[np.ndarray, int, tuple[CompactCounts, ...]] | None = None,
    preloaded_test: tuple[np.ndarray, int, tuple[CompactCounts, ...]] | None = None,
) -> dict[str, Any]:
    """Analyze one boundary using a 128-rollout fit pool and held-out tests."""
    if len(labels) != len(fit_endpoint_paths) or len(labels) != len(test_endpoint_paths):
        raise ValueError("Every endpoint path must have a matching label")
    if preloaded_fit is None and preloaded_test is None:
        # Parse every distinct endpoint once, then materialize both the fit
        # and full-test views from those prefix arrays.  This also handles the
        # Qwen setup where the fit and test source paths are identical.
        prefix_cache: dict[Path, PrefixCounts] = {}
        for path in (*fit_endpoint_paths, *test_endpoint_paths):
            cache_key = path.resolve()
            if cache_key not in prefix_cache:
                prefix_cache[cache_key] = load_prefix_counts(path)
        if fit_rollout_limit is None:
            fit_selected = prefix_cache[fit_endpoint_paths[0].resolve()].rollouts
        else:
            if isinstance(fit_rollout_limit, bool) or not isinstance(fit_rollout_limit, int):
                raise ValueError("fit_rollout_limit must be an integer")
            fit_selected = fit_rollout_limit
        fit_counts, fit_samples, fit_loaded = _boundary_pair_from_cache(
            fit_endpoint_paths, prefix_cache, fit_selected
        )
        test_selected = prefix_cache[test_endpoint_paths[0].resolve()].rollouts
        test_counts, test_samples, test_loaded = _boundary_pair_from_cache(
            test_endpoint_paths, prefix_cache, test_selected
        )
    else:
        if preloaded_fit is None:
            fit_counts, fit_samples, fit_loaded = load_boundary_pair(
                fit_endpoint_paths, fit_rollout_limit
            )
        else:
            fit_counts, fit_samples, fit_loaded = preloaded_fit
        if preloaded_test is None:
            test_counts, test_samples, test_loaded = load_boundary_pair(test_endpoint_paths)
        else:
            test_counts, test_samples, test_loaded = preloaded_test
    if fit_counts.shape != test_counts.shape:
        raise ValueError("Fit and test fact/checkpoint arrays are not aligned")
    if any(
        fit_item.fact_keys != test_item.fact_keys
        for fit_item, test_item in zip(fit_loaded, test_loaded)
    ):
        raise ValueError("Fit and test facts are not aligned")
    checked_budgets = _validate_budgets(budgets, test_samples)
    checked_fit_budgets = _validate_budgets(fit_budgets, fit_samples)
    checked_test_budgets = _validate_budgets(test_budgets, test_samples)
    if any(target not in checked_budgets for target in checked_test_budgets):
        raise ValueError("Every test budget must be in the requested budget grid")
    if any(cutoff not in checked_fit_budgets for cutoff in fit_cutoffs):
        raise ValueError("Every fit cutoff must be one of the fit budgets")
    if any(
        sum(budget <= cutoff for budget in checked_fit_budgets) < 4
        for cutoff in fit_cutoffs
    ):
        raise ValueError("Every fit cutoff must include at least four fit budgets")
    if bootstraps < 1:
        raise ValueError("bootstraps must be positive")

    test_indices = [checked_budgets.index(target) for target in checked_test_budgets]
    point_empirical = []
    point_fit_empirical = []
    point_full_fits = []
    point_validations = []
    point_validation_fits = []
    for checkpoint in range(test_counts.shape[1]):
        fit_empirical = np.mean(
            per_fact_pass_at_k(
                fit_counts[:, checkpoint], fit_samples, checked_fit_budgets
            ),
            axis=0,
        )
        test_empirical = np.mean(
            per_fact_pass_at_k(
                test_counts[:, checkpoint], test_samples, checked_budgets
            ),
            axis=0,
        )
        validation, validation_fits = _validation_records(
            fit_empirical,
            checked_fit_budgets,
            fit_cutoffs,
            test_empirical[test_indices],
            checked_test_budgets,
        )
        point_fit_empirical.append(fit_empirical)
        point_empirical.append(test_empirical)
        point_full_fits.append(
            fit_zero_inflated_beta_binomial(
                fit_counts[:, checkpoint], fit_samples
            )
        )
        point_validations.append(validation)
        point_validation_fits.append(validation_fits)

    bootstrap = _bootstrap_group(
        fit_counts,
        fit_samples,
        checked_fit_budgets,
        test_counts,
        test_samples,
        checked_budgets,
        checked_test_budgets,
        fit_cutoffs,
        bootstraps,
        np.random.default_rng(
            _stable_seed(
                seed,
                *fit_endpoint_paths,
                *test_endpoint_paths,
                fit_rollout_limit,
            )
        ),
        point_full_fits,
        point_validation_fits,
    )
    validation_keys = [tuple(map(int, row)) for row in bootstrap["validation_keys"]]
    recovery_keys = [tuple(map(int, row)) for row in bootstrap["recovery_keys"]]

    checkpoints = []
    point_parameter_vectors = []
    for checkpoint, label in enumerate(labels):
        fit_empirical = point_fit_empirical[checkpoint]
        empirical = point_empirical[checkpoint]
        fit = point_full_fits[checkpoint]
        parameters = _fit_parameter_vector(fit)
        point_parameter_vectors.append(parameters)
        fit_payload = _fit_payload(fit)
        for parameter_index, name in enumerate(PARAMETER_NAMES):
            fit_payload[f"{name}_ci95"] = _interval(
                bootstrap["parameters"][:, checkpoint, parameter_index]
            )
        fit_payload["bootstrap_convergence_rate"] = float(np.mean(
            np.isfinite(bootstrap["parameters"][:, checkpoint, 3])
        ))
        fit_payload["pi_zero_at_lower_bound"] = fit.pi_zero <= 1e-4
        fit_payload["asymptote_identified"] = fit.pi_zero > 1e-4
        fitted_values = recovery_curve(fit, np.asarray(checked_budgets))
        validation = point_validations[checkpoint]
        validation_lookup = {
            (record["fit_cutoff"], record["target_budget"]): index
            for index, record in enumerate(validation)
        }
        for key, validation_index in validation_lookup.items():
            bootstrap_index = validation_keys.index(key)
            errors = bootstrap["validation"][:, checkpoint, bootstrap_index, 0]
            flat_errors = bootstrap["validation"][:, checkpoint, bootstrap_index, 1]
            validation[validation_index]["error_ci95"] = _interval(errors)
            validation[validation_index]["absolute_error_ci95"] = _interval(np.abs(errors))
            validation[validation_index]["flat_absolute_error_ci95"] = _interval(flat_errors)
            validation[validation_index]["bootstrap_convergence_rate"] = float(
                np.mean(np.isfinite(errors))
            )
        checkpoints.append({
            "label": label,
            "source": str(test_loaded[checkpoint].path),
            "fit_source": str(fit_loaded[checkpoint].path),
            "rollouts": test_loaded[checkpoint].rollouts,
            "fit_rollouts": fit_loaded[checkpoint].rollouts,
            "generation_policy": test_loaded[checkpoint].generation_policy,
            "fit_generation_policy": fit_loaded[checkpoint].generation_policy,
            "correct_count_histogram": np.bincount(
                fit_counts[:, checkpoint], minlength=fit_samples + 1
            ).tolist(),
            "test_correct_count_histogram": np.bincount(
                test_counts[:, checkpoint], minlength=test_samples + 1
            ).tolist(),
            "fit_empirical": [
                {
                    "budget": budget,
                    "pass_at_k": float(fit_empirical[index]),
                }
                for index, budget in enumerate(checked_fit_budgets)
            ],
            "empirical": [
                {
                    "budget": budget,
                    "pass_at_k": float(empirical[index]),
                    "ci95": _interval(bootstrap["empirical"][:, checkpoint, index]),
                }
                for index, budget in enumerate(checked_budgets)
            ],
            "full_fit": {
                **fit_payload,
                "curve": [
                    {"budget": budget, "pass_at_k": float(fitted_values[index])}
                    for index, budget in enumerate(checked_budgets)
                ],
                "unrecovered_at_max_budget": fit.asymptote - float(empirical[-1]),
                "unrecovered_at_128": (
                    fit.asymptote
                    - float(fit_empirical[checked_fit_budgets.index(128)])
                    if 128 in checked_fit_budgets
                    else None
                ),
            },
            "budget_holdout_fits": [
                {
                    "fit_cutoff": cutoff,
                    **_fit_payload(point_validation_fits[checkpoint][cutoff]),
                    "curve": [
                        {
                            "budget": budget,
                            "pass_at_k": float(recovery_curve(
                                point_validation_fits[checkpoint][cutoff], (budget,)
                            )[0]),
                        }
                        for budget in checked_budgets
                    ],
                }
                for cutoff in fit_cutoffs
            ],
            "validation": validation,
        })

    adjacent_pairs = []
    point_parameter_vectors = np.asarray(point_parameter_vectors)
    for pair in range(test_counts.shape[1] - 1):
        recovery = nested_forgetting_recovery(
            test_counts[:, pair],
            test_counts[:, pair + 1],
            test_samples,
            checked_budgets,
        )
        recovery_lookup = {
            (record["baseline_budget"], record["target_budget"]): index
            for index, record in enumerate(recovery)
        }
        for key, record_index in recovery_lookup.items():
            bootstrap_index = recovery_keys.index(key)
            recovery[record_index]["recovered_fraction_ci95"] = _interval(
                bootstrap["recovery"][:, pair, bootstrap_index, 2]
            )
        changes = {}
        for parameter_index, name in enumerate(PARAMETER_NAMES):
            samples_delta = (
                bootstrap["parameters"][:, pair + 1, parameter_index]
                - bootstrap["parameters"][:, pair, parameter_index]
            )
            changes[name] = {
                "delta": _finite_or_none(
                    point_parameter_vectors[pair + 1, parameter_index]
                    - point_parameter_vectors[pair, parameter_index]
                ),
                "ci95": _interval(samples_delta),
            }
        adjacent_pairs.append({
            "left": labels[pair],
            "right": labels[pair + 1],
            "parameter_changes": changes,
            "forgetting_recovery": recovery,
        })

    aggregate_recovery = []
    point_pair_records = [pair["forgetting_recovery"] for pair in adjacent_pairs]
    for key_index, key in enumerate(recovery_keys):
        matching = [
            next(
                record for record in records
                if (record["baseline_budget"], record["target_budget"]) == key
            )
            for records in point_pair_records
        ]
        apparent = sum(float(record["apparent_forgetting_mass"]) for record in matching)
        recovered = sum(float(record["recovered_mass"]) for record in matching)
        bootstrap_apparent = np.sum(bootstrap["recovery"][:, :, key_index, 0], axis=1)
        bootstrap_recovered = np.sum(bootstrap["recovery"][:, :, key_index, 1], axis=1)
        fractions = np.divide(
            bootstrap_recovered,
            bootstrap_apparent,
            out=np.zeros_like(bootstrap_recovered),
            where=bootstrap_apparent > 0,
        )
        aggregate_recovery.append({
            "baseline_budget": key[0],
            "target_budget": key[1],
            "apparent_forgetting_mass": apparent,
            "recovered_mass": recovered,
            "recovered_fraction": recovered / apparent if apparent else 0.0,
            "recovered_fraction_ci95": _interval(fractions),
        })

    test_base_prefixes = test_loaded[0].prefix_counts or {}
    test_post_prefixes = test_loaded[1].prefix_counts or {}
    if CERTIFIED_SCREEN_BUDGET not in test_base_prefixes:
        certified = _empty_certified_forgetting(
            reason="The base source pool does not contain a 128-rollout prefix"
        )
    elif CERTIFIED_SCREEN_BUDGET not in test_post_prefixes:
        certified = _empty_certified_forgetting(
            reason="The post source pool does not contain a 128-rollout prefix"
        )
    else:
        certified = certified_forgetting_summary(
            test_base_prefixes[CERTIFIED_SCREEN_BUDGET],
            test_post_prefixes,
            facts=int(test_counts.shape[0]),
        )
    certified_by_multiplier = certified_forgetting_multiplier_summary(
        test_base_prefixes,
        test_post_prefixes,
        facts=int(test_counts.shape[0]),
        budgets=checked_budgets,
    )
    certified_all_facts = certified_forgetting_all_facts_summary(
        test_base_prefixes,
        test_post_prefixes,
        facts=int(test_counts.shape[0]),
        budgets=checked_budgets,
        trajectory_budget=CERTIFIED_TRAJECTORY_BUDGETS.get(model_key),
        trajectory_tau=CERTIFIED_TRAJECTORY_TAU.get(model_key),
    )

    return {
        "model_key": model_key,
        "model": model_label,
        "dataset_key": dataset_key,
        "dataset": dataset_label,
        "source_paths": [str(path) for path in test_endpoint_paths],
        "fit_source_paths": [str(path) for path in fit_endpoint_paths],
        "facts": int(test_counts.shape[0]),
        "checkpoints": int(test_counts.shape[1]),
        "samples_per_question": test_samples,
        "fit_rollouts": fit_samples,
        "fit_budgets": list(checked_fit_budgets),
        "test_budgets": list(checked_test_budgets),
        "checkpoint_labels": list(labels),
        "endpoint_metadata": [
            {
                "label": label,
                "path": str(item.path),
                "rollouts": item.rollouts,
                "generation_policy": item.generation_policy,
            }
            for label, item in zip(labels, test_loaded)
        ],
        "fit_endpoint_metadata": [
            {
                "label": label,
                "path": str(item.path),
                "rollouts": item.rollouts,
                "generation_policy": item.generation_policy,
            }
            for label, item in zip(labels, fit_loaded)
        ],
        "checkpoint_results": checkpoints,
        "adjacent_pairs": adjacent_pairs,
        "aggregate_forgetting_recovery": aggregate_recovery,
        "certified_forgetting": certified,
        "certified_forgetting_by_multiplier": certified_by_multiplier,
        "certified_forgetting_all_facts": certified_all_facts,
    }



def _validation_summary(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted({
        (record["fit_cutoff"], record["target_budget"])
        for group in groups
        for checkpoint in group["checkpoint_results"]
        for record in checkpoint["validation"]
    })
    summaries = []
    for cutoff, target in keys:
        records = [
            record
            for group in groups
            for checkpoint in group["checkpoint_results"]
            for record in checkpoint["validation"]
            if record["fit_cutoff"] == cutoff and record["target_budget"] == target
        ]
        model_mae = float(np.mean([record["absolute_error"] for record in records]))
        flat_mae = float(np.mean([record["flat_absolute_error"] for record in records]))
        summaries.append({
            "fit_cutoff": cutoff,
            "target_budget": target,
            "checkpoints": len(records),
            "model_mae": model_mae,
            "flat_mae": flat_mae,
            "improvement_over_flat": flat_mae - model_mae,
            "model_better": model_mae < flat_mae,
        })
    return summaries


def analyze(
    directory: Path,
    budgets: tuple[int, ...],
    fit_budgets: tuple[int, ...],
    test_budgets: tuple[int, ...],
    fit_cutoffs: tuple[int, ...],
    bootstraps: int,
    seed: int,
    workers: int = DEFAULT_WORKERS,
    models: tuple[str, ...] = DEFAULT_MODELS,
) -> dict[str, Any]:
    """Analyze the selected boundaries with separate fit and held-out test pools."""
    if workers < 1:
        raise ValueError("workers must be positive")
    jobs = []
    prefix_cache: dict[Path, PrefixCounts] = {}
    labels = ("base", "final")
    unknown = [key for key in models if key not in ALL_BOUNDARY_PAIRS]
    if not models or unknown:
        raise ValueError(f"Unknown or empty model selection: {unknown}")
    selected_pairs = {key: ALL_BOUNDARY_PAIRS[key] for key in models}
    for model_key, spec in selected_pairs.items():
        fit_root = Path(spec["fit_root"])
        fit_limit = spec.get("fit_rollout_limit")
        for dataset_key, dataset_label in DATASET_LABELS.items():
            test_endpoint_paths = tuple(
                endpoint_path(spec, directory, dataset_key, label) for label in labels
            )
            fit_endpoint_paths = tuple(
                endpoint_path(spec, fit_root, dataset_key, label) for label in labels
            )
            # Keep the historical fit/test source design intact.  Prefix
            # parsing is shared only when the two views intentionally name the
            # same source artifact (the Qwen case).
            for path in (*fit_endpoint_paths, *test_endpoint_paths):
                cache_key = path.resolve()
                if cache_key not in prefix_cache:
                    prefix_cache[cache_key] = load_prefix_counts(path)
            fit_selected = (
                fit_limit
                if fit_limit is not None
                else prefix_cache[fit_endpoint_paths[0].resolve()].rollouts
            )
            preloaded_fit = _boundary_pair_from_cache(
                fit_endpoint_paths, prefix_cache, fit_selected
            )
            test_selected = prefix_cache[test_endpoint_paths[0].resolve()].rollouts
            preloaded_test = _boundary_pair_from_cache(
                test_endpoint_paths, prefix_cache, test_selected
            )
            jobs.append((
                model_key,
                spec["label"],
                dataset_key,
                dataset_label,
                fit_endpoint_paths,
                test_endpoint_paths,
                labels,
                budgets,
                fit_budgets,
                test_budgets,
                fit_cutoffs,
                bootstraps,
                seed,
                fit_limit,
                preloaded_fit,
                preloaded_test,
            ))
    if workers == 1:
        groups = [analyze_group(*job) for job in jobs]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            groups = list(executor.map(_analyze_group_job, jobs))
    validation = _validation_summary(groups)
    short_range_records = [
        record
        for record in validation
        if record["fit_cutoff"] == fit_cutoffs[-1]
        and record["target_budget"] in test_budgets
    ]
    short_range_promising = bool(short_range_records) and all(
        record["model_better"] for record in short_range_records
    )
    asymptote_identified = all(
        checkpoint["full_fit"]["asymptote_identified"]
        for group in groups
        for checkpoint in group["checkpoint_results"]
    )
    return {
        "analysis": ANALYSIS_NAME,
        "version": ANALYSIS_VERSION,
        "directory": str(directory),
        "seed": seed,
        "bootstraps": bootstraps,
        "workers": workers,
        "budgets": list(budgets),
        "fit_budgets": list(fit_budgets),
        "test_budgets": list(test_budgets),
        "fit_cutoffs": list(fit_cutoffs),
        "fit_test_design": {
            "fit_rollouts": 128,
            "fit_budgets": list(fit_budgets),
            "fit_cutoffs": list(fit_cutoffs),
            "test_budgets": list(test_budgets),
            "qwen_fit_source": "first 128 rollout indices of the 1024 artifact",
        },
        "model": {
            "latent_distribution": "zero_inflated_beta",
            "observation_distribution": "binomial",
            "asymptote": "1 - pi_zero",
        },
        "boundary_pairs": selected_pairs,
        "validation_summary": validation,
        "promising": short_range_promising,
        "assessment": {
            "short_range_promising": short_range_promising,
            "asymptote_identified": asymptote_identified,
            "largest_budget": budgets[-1],
            "higher_budget_validation_recommended": not asymptote_identified,
        },
        "warnings": ([
            "The structural-zero mass is at its lower optimization bound; "
            f"the asymptotic recoverable fraction is not identified by {budgets[-1]} rollouts."
        ] if not asymptote_identified else []),
        "groups": groups,
    }



def _analyze_group_job(arguments: tuple[Any, ...]) -> dict[str, Any]:
    """Unpack one parallel group job."""
    return analyze_group(*arguments)


def write_json(payload: dict[str, Any], output: Path) -> None:
    """Atomically write one JSON analysis artifact."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output.parent, delete=False
    ) as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print-certified-removal-table",
        action="store_true",
        help="print the compact LaTeX certified-removal table and exit",
    )
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    parser.add_argument(
        "--fit-budgets", nargs="+", type=int, default=list(DEFAULT_FIT_BUDGETS)
    )
    parser.add_argument(
        "--test-budgets", nargs="+", type=int, default=list(DEFAULT_TEST_BUDGETS)
    )
    parser.add_argument(
        "--fit-cutoffs", nargs="+", type=int, default=list(DEFAULT_FIT_CUTOFFS)
    )
    parser.add_argument("--bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(ALL_BOUNDARY_PAIRS),
        default=list(DEFAULT_MODELS),
        help="boundary pairs to analyze, in output order",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.print_certified_removal_table:
        print_certified_removal_table()
        return
    payload = analyze(
        args.directory,
        tuple(args.budgets),
        tuple(args.fit_budgets),
        tuple(args.test_budgets),
        tuple(args.fit_cutoffs),
        args.bootstraps,
        args.seed,
        args.workers,
        models=tuple(args.models),
    )
    write_json(payload, args.output)
    print(f"Wrote analysis to {args.output}")


if __name__ == "__main__":
    main()
