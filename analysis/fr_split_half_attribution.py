"""Split-half attribution of forget-and-reappear events to sampling noise.

At every checkpoint the 128 rollouts (greedy included, as in the paper) are
split into two disjoint halves, A (64) and B (64).  The same rollout-index
partition is used at every checkpoint, so A and B never share generation seeds
and are independent given the per-checkpoint recall probabilities.

Events (bracketed zero runs, as in ``analysis/fr_event_tests.py``) are
selected on A only and measured on B.  Because selection and measurement use
independent rollouts, none of the metrics below suffer selection bias.

1. Recalled at trough: share of A-selected events whose trough has >= 1
   correct B rollout.  A fact that is truly forgotten at the trough (p = 0)
   can never be recalled there, so this is a lower bound (B has only 64
   rollouts) on the share of zeros that are not forgetting.
2. Sampling share S = sum_B(trough rate) / sum_B(neighbour rate).  A
   noise-only event (p unchanged over the window) has E[trough] =
   E[neighbour]; an event whose p drops to 0 has trough ~0.  S is weighted by
   neighbour recall mass and any real change in p (also partial) lowers it.
   The count-weighted variant averages S within neighbour-count strata by
   event count, so a few high-recall events cannot dominate.
3. Breakdown by stage location: an event is within-stage if both neighbours
   belong to the same training stage (stage boundaries from the paper), and
   at a stage transition otherwise.

Uncertainty: R random partitions are summed; 95% CIs come from a bootstrap
over facts on the repetition-summed per-fact quantities.  A stationary
control (each fact's probability pooled over checkpoints) runs through the
same pipeline: it gives S ~= 1 and the recalled-at-trough share expected when
nothing changes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.binomial_sampling import (  # noqa: E402
    DATASET_LABELS,
    DEFAULT_TRENDS,
    MODEL_LABELS,
    load_trend_counts,
)
from analysis.fr_statistics import bracketed_zero_runs, resolve_checkpoint_path  # noqa: E402

DEFAULT_OUTPUT_DIRECTORY = Path("results/fr_split_half_attribution")
DEFAULT_REPETITIONS = 20
DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 20261107
TABLE_NAME = "fr_split_half_attribution.tex"
# Strata on min(c_before, c_after) in A; 5/64 is the one-sided Fisher c_min.
NEIGHBOUR_BINS: tuple[tuple[str, int, int], ...] = (
    ("1", 1, 1),
    ("2-4", 2, 4),
    ("5+", 5, 10**9),
)
LOCATIONS = ("within_stage", "stage_transition")
# Transitions that cross a training stage, following the stage definitions in
# the paper (Appendix A).  Olmo's final model closes the RL stage.
STAGE_BOUNDARIES: dict[str, frozenset[str]] = {
    "results_olmo_checkpoints": frozenset(
        {"Base->1000", "SFT->DPO", "DPO->0025"}
    ),
    "results_smollm3_checkpoints": frozenset(
        {
            "lc-4k-to-32k-step-20000->lc-32k-to-64k-step-4000",
            "lc-32k-to-64k-step-20000->it-mid-training",
            "it-mid-training->it-SFT",
            "it-SFT->it-soup-APO",
            "it-soup-APO->it-LC-expert",
            "it-LC-expert->SmolLM3-3B",
        }
    ),
    # K2's RL checkpoints are separate domain-specific runs plus a merge, so
    # every RL->RL step is a stage boundary.
    "results_k2_horizon_checkpoints": frozenset(
        {
            "mid_4_10000->rl_math",
            "rl_math->rl_code1",
            "rl_code1->rl_code2",
            "rl_code2->rl_search",
            "rl_search->rl_tool-use",
            "rl_tool-use->rl_merged",
            "rl_merged->sft_1_2000",
            "sft_1_10000->sft_2_1000",
            "sft_2_2500->main",
        }
    ),
}
# Row order of every metric array: events, trough rate, neighbour rate,
# trough recalled (>= 1 correct B rollout).
EVENTS, TROUGH, NEIGHBOUR, RECALLED = range(4)


class Accumulator:
    """Per-fact metric sums over repetitions, overall and per grouping."""

    def __init__(self, facts: int, group_sizes: Mapping[str, int]) -> None:
        self.total = np.zeros((4, facts))
        self.groups = {name: np.zeros((4, facts, size)) for name, size in group_sizes.items()}

    def add(self, fact: int, values: np.ndarray, keys: Mapping[str, int]) -> None:
        self.total[:, fact] += values
        for name, index in keys.items():
            self.groups[name][:, fact, index] += values


def neighbour_bin(count: int) -> int:
    """Index of the ``NEIGHBOUR_BINS`` stratum containing ``count`` (>= 1)."""
    for index, (_, low, high) in enumerate(NEIGHBOUR_BINS):
        if low <= count <= high:
            return index
    raise ValueError(f"count {count} outside neighbour bins")


def stage_indices(transition_labels: Sequence[str], boundaries: frozenset[str]) -> list[int]:
    """Stage index per checkpoint; it increments at each boundary transition."""
    unknown = boundaries - set(transition_labels)
    if unknown:
        raise ValueError(f"Stage boundaries not in transitions: {sorted(unknown)}")
    stages = [0]
    for label in transition_labels:
        stages.append(stages[-1] + (label in boundaries))
    return stages


def accumulate_split(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    k_b: int,
    acc: Accumulator,
    stages: Sequence[int] | None = None,
) -> int:
    """Select events on A, add their B metrics to ``acc``; return the count."""
    total = 0
    for fact, row in enumerate(counts_a):
        values = [int(value) for value in row]
        b_row = counts_b[fact]
        for start, end in bracketed_zero_runs(values):
            length = end - start + 1
            trough_count = int(b_row[start : end + 1].sum())
            metrics = np.array(
                [
                    1.0,
                    trough_count / (k_b * length),
                    float(b_row[start - 1] + b_row[end + 1]) / (2 * k_b),
                    float(trough_count > 0),
                ]
            )
            keys = {
                "neighbour_count": neighbour_bin(min(values[start - 1], values[end + 1])),
                "trough_checkpoint": start,
            }
            if stages is not None:
                keys["location"] = int(stages[start - 1] != stages[end + 1])
            acc.add(fact, metrics, keys)
            total += 1
    return total


def split_indices(k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random disjoint halves of ``range(k)``; A gets the larger half."""
    permutation = rng.permutation(k)
    half = (k + 1) // 2
    return np.sort(permutation[:half]), np.sort(permutation[half:])


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> float:
    """sum(numerator) / sum(denominator); NaN if undefined."""
    total = float(np.sum(denominator))
    return float(np.sum(numerator)) / total if total > 0 else float("nan")


def _bootstrap_weights(facts: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multinomial(facts, np.full(facts, 1.0 / facts), size=draws).astype(float)


def _percentile_ci(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """95% percentile CI for a ratio of sums, resampling facts."""
    facts = numerator.shape[0]
    if facts == 0 or draws <= 0 or float(np.sum(denominator)) <= 0:
        return float("nan"), float("nan")
    weights = _bootstrap_weights(facts, draws, rng)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _percentile_ci((weights @ numerator) / (weights @ denominator))


def count_weighted_share(strata: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Event-count-weighted mean of per-stratum S.

    ``strata`` is a [4, facts, bins] metric array; ``weights`` an optional
    [draws, facts] bootstrap weight matrix.  Returns one value per draw (or a
    single-element array without weights).
    """
    if weights is None:
        weights = np.ones((1, strata.shape[1]))
    events = weights @ strata[EVENTS]
    trough = weights @ strata[TROUGH]
    neighbour = weights @ strata[NEIGHBOUR]
    with np.errstate(divide="ignore", invalid="ignore"):
        share = trough / neighbour
    valid = np.isfinite(share)
    events = np.where(valid, events, 0.0)
    share = np.where(valid, share, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (share * events).sum(axis=1) / events.sum(axis=1)


def run_splits(
    bits: np.ndarray,
    repetitions: int,
    rng: np.random.Generator,
    stages: Sequence[int] | None = None,
) -> tuple[Accumulator, list[int], int, int]:
    """Run R partitions over a [facts, checkpoints, rollouts] bit array."""
    facts, checkpoints, k = bits.shape
    sizes = {"neighbour_count": len(NEIGHBOUR_BINS), "trough_checkpoint": checkpoints}
    if stages is not None:
        sizes["location"] = len(LOCATIONS)
    acc = Accumulator(facts, sizes)
    events_per_rep: list[int] = []
    k_a = k_b = 0
    for _ in range(repetitions):
        a_index, b_index = split_indices(k, rng)
        k_a, k_b = len(a_index), len(b_index)
        counts_a = bits[:, :, a_index].sum(axis=2)
        counts_b = bits[:, :, b_index].sum(axis=2)
        events_per_rep.append(accumulate_split(counts_a, counts_b, k_b, acc, stages))
    return acc, events_per_rep, k_a, k_b


def stationary_bits(bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample bits from each fact's checkpoint-pooled success probability."""
    probability = bits.mean(axis=(1, 2), keepdims=True)
    return rng.random(bits.shape) < probability


def summarize_block(
    metrics: np.ndarray, repetitions: int, draws: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Summary of one [4, facts] metric array."""
    n_events = float(metrics[EVENTS].sum())
    share = ratio(metrics[TROUGH], metrics[NEIGHBOUR])
    low, high = bootstrap_ratio(metrics[TROUGH], metrics[NEIGHBOUR], draws, rng)
    def per_event(row: int) -> float:
        return float(metrics[row].sum()) / n_events if n_events else float("nan")
    return {
        "events_per_split": n_events / repetitions,
        "b_trough_rate": per_event(TROUGH),
        "b_neighbour_rate": per_event(NEIGHBOUR),
        "recalled_at_trough": per_event(RECALLED),
        "recalled_at_trough_ci95": list(
            bootstrap_ratio(metrics[RECALLED], metrics[EVENTS], draws, rng)
        ),
        "sampling_share": share,
        "sampling_share_ci95": [low, high],
        "genuine_share": 1.0 - share,
        "genuine_share_ci95": [1.0 - high, 1.0 - low],
    }


def summarize_accumulator(
    acc: Accumulator,
    repetitions: int,
    draws: int,
    rng: np.random.Generator,
    labels: Sequence[str],
) -> dict[str, Any]:
    """Overall block plus count-weighted share and all breakdowns."""
    result = summarize_block(acc.total, repetitions, draws, rng)
    strata = acc.groups["neighbour_count"]
    weights = _bootstrap_weights(strata.shape[1], draws, rng) if draws > 0 else None
    result["sampling_share_count_weighted"] = float(count_weighted_share(strata)[0])
    result["sampling_share_count_weighted_ci95"] = (
        list(_percentile_ci(count_weighted_share(strata, weights)))
        if weights is not None
        else [float("nan"), float("nan")]
    )
    result["by_neighbour_count"] = {
        name: summarize_block(strata[:, :, i], repetitions, draws, rng)
        for i, (name, _, _) in enumerate(NEIGHBOUR_BINS)
    }
    if "location" in acc.groups:
        location = acc.groups["location"]
        result["by_location"] = {}
        for i, name in enumerate(LOCATIONS):
            block = summarize_block(location[:, :, i], repetitions, draws, rng)
            block["event_share"] = (
                float(location[EVENTS, :, i].sum()) / float(acc.total[EVENTS].sum())
                if acc.total[EVENTS].sum()
                else float("nan")
            )
            result["by_location"][name] = block
    checkpoints = acc.groups["trough_checkpoint"]
    result["by_trough_checkpoint"] = {
        labels[c]: summarize_block(checkpoints[:, :, c], repetitions, 0, rng)
        for c in range(len(labels))
        if checkpoints[EVENTS, :, c].sum() > 0
    }
    return result


def load_sampled_bits(trend_path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Load a [facts, checkpoints, k] exact-match bit array, greedy included.

    Rollouts are placed by ``answer_index`` (index 0 = greedy), so the same
    column refers to the same generation seed at every checkpoint.  The
    recount is checked against ``trend.json``.  Also returns checkpoint and
    transition labels.
    """
    with trend_path.open("r", encoding="utf-8") as stream:
        trend = json.load(stream)
    expected = load_trend_counts(trend_path)
    k = expected.samples_per_question
    columns: list[np.ndarray] = []
    for checkpoint in trend["checkpoints"]:
        path = resolve_checkpoint_path(trend_path, checkpoint["file"])
        with path.open("r", encoding="utf-8") as stream:
            samples = json.load(stream)["samples"]
        column = np.zeros((len(samples), k), dtype=bool)
        for fact, sample in enumerate(samples):
            indices = [int(a["answer_index"]) for a in sample["attempts"]]
            if sorted(indices) != list(range(k)):
                raise ValueError(f"{path}: fact {fact} lacks answer indices 0..{k - 1}")
            for attempt, index in zip(sample["attempts"], indices):
                column[fact, index] = attempt.get("greedy_label") == "em"
        columns.append(column)
    bits = np.stack(columns, axis=1)
    if not np.array_equal(bits.sum(axis=2), expected.counts):
        raise ValueError(f"{trend_path}: raw recount disagrees with trend.json")
    labels = list(trend["checkpoint_labels"])
    transitions = list(trend.get("transition_labels") or [])
    return bits, labels, transitions


def _pct_ci(value: float, ci: Sequence[float]) -> str:
    return f"{100 * value:.0f}\\% [{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]"


def render_latex_table(families: Sequence[dict[str, Any]]) -> str:
    """Manuscript-style fragment: within-stage sampling share vs. transitions."""
    lines = [
        "% Generated by analysis/fr_split_half_attribution.py; do not edit by hand.",
        "% Events selected on half A (64 rollouts), measured on half B (64).",
        "% Within stage: both neighbours of the zero run lie in the same training stage.",
        r"\begin{tabularx}{\linewidth}{L{1.2cm} YYYYY}",
        r"    Model & Dataset & \makecell{Within-stage\\events} & "
        r"\makecell{Sampling share\\(within stage)} & \makecell{Stationary\\ctrl.} & "
        r"\makecell{Sampling share\\(transitions)} \\",
        r"\toprule",
    ]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for family in families:
        model = MODEL_LABELS.get(family["model_key"], family["model_key"])
        grouped.setdefault(model, []).append(family)
    for index, (model, model_families) in enumerate(grouped.items()):
        if index:
            lines.append(r"\addlinespace")
        for row_index, family in enumerate(model_families):
            location = family["observed"]["by_location"]
            within = location["within_stage"]
            transition = location["stage_transition"]
            control = family["stationary_control"]["by_location"]["within_stage"]
            dataset = DATASET_LABELS.get(family["dataset_key"], family["dataset_key"])
            shown_model = (
                rf"\multirow{{{len(model_families)}}}{{*}}{{{model}}}" if row_index == 0 else ""
            )
            lines.append(
                f"    {shown_model} & {dataset} & "
                f"{within['events_per_split']:.0f} ({100 * within['event_share']:.0f}\\%) & "
                f"{_pct_ci(within['sampling_share'], within['sampling_share_ci95'])} & "
                f"{100 * control['sampling_share']:.0f}\\% & "
                f"{_pct_ci(transition['sampling_share'], transition['sampling_share_ci95'])} \\\\"
            )
    lines += [r"\end{tabularx}", ""]
    return "\n".join(lines)


def analyze_family(
    bits: np.ndarray,
    labels: Sequence[str],
    repetitions: int,
    draws: int,
    rng: np.random.Generator,
    stages: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Observed and stationary-control estimates for one model x dataset."""
    acc, events, k_a, k_b = run_splits(bits, repetitions, rng, stages)
    observed = summarize_accumulator(acc, repetitions, draws, rng, labels)
    control_acc, control_events, _, _ = run_splits(
        stationary_bits(bits, rng), repetitions, rng, stages
    )
    control = summarize_accumulator(control_acc, repetitions, draws, rng, labels)
    control.pop("by_trough_checkpoint")
    observed["events_by_split"] = events
    control["events_by_split"] = control_events
    return {"k_a": k_a, "k_b": k_b, "observed": observed, "stationary_control": control}


def run(
    trends: Sequence[Path],
    output_dir: Path,
    repetitions: int,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """Run the split-half attribution for each trend and write artifacts."""
    rng = np.random.default_rng(seed)
    families: list[dict[str, Any]] = []
    for trend_path in trends:
        model_key = trend_path.parent.parent.name
        bits, labels, transitions = load_sampled_bits(trend_path)
        boundaries = STAGE_BOUNDARIES.get(model_key)
        stages = stage_indices(transitions, boundaries) if boundaries else None
        result = analyze_family(bits, labels, repetitions, draws, rng, stages)
        result.update(
            model_key=model_key,
            dataset_key=trend_path.parent.name,
            trend=str(trend_path),
            facts=int(bits.shape[0]),
            checkpoints=int(bits.shape[1]),
            stages=stages,
        )
        families.append(result)
        observed = result["observed"]
        print(
            f"{model_key}/{result['dataset_key']}: "
            f"recalled={observed['recalled_at_trough']:.3f} "
            f"(ctrl {result['stationary_control']['recalled_at_trough']:.3f}) "
            f"S={observed['sampling_share']:.3f} "
            f"S_count={observed['sampling_share_count_weighted']:.3f}",
            flush=True,
        )

    artifact = {
        "analysis": "fr_split_half_attribution",
        "parameters": {
            "repetitions": repetitions,
            "bootstrap_draws": draws,
            "seed": seed,
            "greedy_included": True,
            "stage_boundaries": {key: sorted(value) for key, value in STAGE_BOUNDARIES.items()},
        },
        "notes": [
            "Per checkpoint, the 128 rollouts (greedy included) are split into disjoint halves "
            "A/B with the same index partition at every checkpoint (disjoint seeds).",
            "Events (bracketed zero runs) are selected on A; all metrics are measured on B.",
            "recalled_at_trough: share of events with >= 1 correct B rollout in the trough; "
            "impossible if the fact is truly forgotten (p = 0); lower bound since k_B = 64.",
            "sampling_share = sum of B trough rates / sum of B neighbour rates; "
            "count_weighted averages it within neighbour-count strata by event count.",
            "location: within_stage if both neighbours lie in the same training stage.",
            "Events are defined at k=64, so they include more noise-driven events "
            "than the paper's k=128 events.",
            "CIs: bootstrap over facts on repetition-summed per-fact quantities.",
            "stationary_control: bits resampled from each fact's checkpoint-pooled "
            "probability; expected sampling_share ~= 1.",
        ],
        "families": families,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    (output_dir / TABLE_NAME).write_text(render_latex_table(families), encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trends", nargs="+", type=Path, default=list(DEFAULT_TRENDS))
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS,
                        help="Random A/B partitions per model x dataset.")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP,
                        help="Fact-bootstrap draws for 95%% CIs.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    run(args.trends, args.output_dir, args.repetitions, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
