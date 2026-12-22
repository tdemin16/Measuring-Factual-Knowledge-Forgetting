"""Per-event tests of forget-and-reappear events with FDR control.

An event is a maximal run of zero-success checkpoints whose adjacent
checkpoints both have at least one success (``bracketed_zero_runs``).  Each
event is tested with two one-sided Fisher exact tests: the preceding
checkpoint against the pooled trough ("forget") and the following checkpoint
against the pooled trough ("reappear").  A forget-and-reappear event requires
both, so its p-value is the intersection--union maximum of the two.  P-values
are Benjamini--Hochberg adjusted across events within each model x dataset
pair and, separately, across all pairs.

Caveat: events are selected because a zero occurred, so these per-event tests
are anti-conservative; few rejections under them therefore understate how much
of the apparent churn is compatible with sampling noise.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import fisher_exact

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.binomial_sampling import (  # noqa: E402
    DATASET_LABELS,
    DEFAULT_TRENDS,
    MODEL_LABELS,
    load_trend_counts,
)
from analysis.fr_statistics import (  # noqa: E402
    benjamini_hochberg,
    bracketed_zero_runs,
    resolve_checkpoint_path,
)

DEFAULT_OUTPUT_DIRECTORY = Path("results/fr_event_tests")
DEFAULT_NO_GREEDY_OUTPUT_DIRECTORY = Path("results/fr_event_tests_no_greedy")
DEFAULT_Q = 0.05
DEFAULT_ALPHA = 0.05
DEFAULT_MIN_EFFECT = 0.05
GREEDY_ANSWER_INDEX = 0
TABLE_NAME = "fr_event_tests.tex"


@dataclass(frozen=True)
class Event:
    """A bracketed zero run for one fact."""

    fact_index: int
    start: int
    end: int
    c_before: int
    c_after: int
    k: int

    @property
    def run_length(self) -> int:
        return self.end - self.start + 1


def extract_events(counts: np.ndarray, k: int) -> list[Event]:
    """Return all bracketed zero runs in a [facts x checkpoints] count matrix."""
    counts = np.asarray(counts)
    if counts.ndim != 2:
        raise ValueError("counts must be a 2-D [facts x checkpoints] array")
    events: list[Event] = []
    for fact_index, row in enumerate(counts):
        values = [int(value) for value in row]
        for start, end in bracketed_zero_runs(values):
            events.append(
                Event(
                    fact_index=fact_index,
                    start=start,
                    end=end,
                    c_before=values[start - 1],
                    c_after=values[end + 1],
                    k=k,
                )
            )
    return events


@lru_cache(maxsize=None)
def zero_trough_p_value(count: int, k: int, run_length: int) -> float:
    """One-sided Fisher p-value for ``count``/k versus 0/(k * run_length)."""
    if not 0 <= count <= k:
        raise ValueError("count must lie in [0, k]")
    if run_length <= 0:
        raise ValueError("run_length must be positive")
    trough = k * run_length
    _, p_value = fisher_exact(
        [[count, k - count], [0, trough]], alternative="greater"
    )
    return float(min(max(p_value, 0.0), 1.0))


@lru_cache(maxsize=None)
def min_detectable_count(k: int, run_length: int, alpha: float) -> int | None:
    """Smallest neighbour count whose zero-trough p-value is <= alpha."""
    for count in range(k + 1):
        if zero_trough_p_value(count, k, run_length) <= alpha:
            return count
    return None


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    phat = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (phat + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(phat * (1 - phat) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def test_event(c_before: int, c_after: int, k: int, run_length: int) -> dict[str, Any]:
    """Return forget, reappear and intersection--union p-values for one event."""
    p_forget = zero_trough_p_value(c_before, k, run_length)
    p_reappear = zero_trough_p_value(c_after, k, run_length)
    return {
        "p_forget": p_forget,
        "p_reappear": p_reappear,
        "p_event": max(p_forget, p_reappear),
        "before_ci95": wilson_interval(c_before, k),
        "after_ci95": wilson_interval(c_after, k),
    }


def analyze_events(
    events: Sequence[Event], q: float, alpha: float, min_effect: float
) -> list[dict[str, Any]]:
    """Test every event and add within-family BH adjustments and flags."""
    rows: list[dict[str, Any]] = []
    for event in events:
        tested = test_event(event.c_before, event.c_after, event.k, event.run_length)
        c_min = min_detectable_count(event.k, event.run_length, alpha)
        min_neighbour = min(event.c_before, event.c_after)
        rows.append(
            {
                **asdict(event),
                "run_length": event.run_length,
                **tested,
                "c_min": c_min,
                "testable": c_min is not None and min_neighbour >= c_min,
                "meets_min_effect": min_neighbour / event.k >= min_effect,
            }
        )
    for key, adjusted_key in (
        ("p_forget", "q_forget"),
        ("p_reappear", "q_reappear"),
        ("p_event", "q_event"),
    ):
        adjusted = benjamini_hochberg([row[key] for row in rows])
        for row, value in zip(rows, adjusted):
            row[adjusted_key] = value
    for row in rows:
        row["sig_forget"] = row["q_forget"] <= q
        row["sig_reappear"] = row["q_reappear"] <= q
        row["sig_event"] = row["q_event"] <= q
        row["sig_event_effect"] = row["sig_event"] and row["meets_min_effect"]
    return rows


def summarize(
    rows: Sequence[dict[str, Any]],
    fact_count: int,
    transition_labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate per-event rows into family-level counts."""
    total = len(rows)
    neighbour_counts = [min(row["c_before"], row["c_after"]) for row in rows]
    histogram: dict[str, int] = {}
    for value in neighbour_counts:
        histogram[str(value)] = histogram.get(str(value), 0) + 1

    def count(flag: str) -> int:
        return sum(1 for row in rows if row[flag])

    summary: dict[str, Any] = {
        "facts": fact_count,
        "facts_with_event": len({row["fact_index"] for row in rows}),
        "events": total,
        "testable_events": count("testable"),
        "untestable_fraction": (total - count("testable")) / total if total else 0.0,
        "sig_forget": count("sig_forget"),
        "sig_reappear": count("sig_reappear"),
        "sig_event": count("sig_event"),
        "sig_event_effect": count("sig_event_effect"),
        "facts_with_sig_event": len(
            {row["fact_index"] for row in rows if row["sig_event"]}
        ),
        "min_neighbour_count_histogram": dict(
            sorted(histogram.items(), key=lambda item: int(item[0]))
        ),
    }
    if transition_labels is not None:
        forget_by_transition = {label: 0 for label in transition_labels}
        reappear_by_transition = {label: 0 for label in transition_labels}
        for row in rows:
            if row["sig_forget"]:
                forget_by_transition[transition_labels[row["start"] - 1]] += 1
            if row["sig_reappear"]:
                reappear_by_transition[transition_labels[row["end"]]] += 1
        summary["sig_forget_by_transition"] = forget_by_transition
        summary["sig_reappear_by_transition"] = reappear_by_transition
    return summary


def load_counts_without_greedy(trend_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Recount exact matches from raw checkpoint files, dropping the greedy slot.

    Returns (counts_without_greedy, counts_with_greedy, k_without_greedy).
    """
    with trend_path.open("r", encoding="utf-8") as stream:
        trend = json.load(stream)
    columns_without: list[list[int]] = []
    columns_with: list[list[int]] = []
    rollouts: set[int] = set()
    for checkpoint in trend["checkpoints"]:
        path = resolve_checkpoint_path(trend_path, checkpoint["file"])
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        samples = payload["samples"]  # File order; validated against trend.json.
        without: list[int] = []
        with_greedy: list[int] = []
        for sample in samples:
            attempts = sample["attempts"]
            rollouts.add(len(attempts))
            if sum(a["answer_index"] == GREEDY_ANSWER_INDEX for a in attempts) != 1:
                raise ValueError(f"{path}: expected exactly one greedy attempt")
            hits = [a.get("greedy_label") == "em" for a in attempts]
            with_greedy.append(sum(hits))
            without.append(
                sum(
                    hit
                    for hit, attempt in zip(hits, attempts)
                    if attempt["answer_index"] != GREEDY_ANSWER_INDEX
                )
            )
        columns_without.append(without)
        columns_with.append(with_greedy)
    if len(rollouts) != 1:
        raise ValueError(f"{trend_path}: inconsistent rollout counts {sorted(rollouts)}")
    k = rollouts.pop() - 1
    return (
        np.asarray(columns_without, dtype=np.int64).T,
        np.asarray(columns_with, dtype=np.int64).T,
        k,
    )


def _family_label(trend_path: Path) -> tuple[str, str]:
    return trend_path.parent.parent.name, trend_path.parent.name


def write_events_csv(path: Path, rows: Sequence[dict[str, Any]], labels: Sequence[str]) -> None:
    """Write one CSV row per event, with checkpoint labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "fact_index", "start", "end", "run_length", "before_label", "trough_labels",
        "after_label", "k", "c_before", "c_after", "p_forget", "p_reappear",
        "p_event", "q_forget", "q_reappear", "q_event", "q_event_pooled", "c_min",
        "testable", "meets_min_effect", "sig_forget", "sig_reappear", "sig_event",
        "sig_event_effect", "sig_event_pooled",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "before_label": labels[row["start"] - 1],
                    "trough_labels": "|".join(labels[row["start"] : row["end"] + 1]),
                    "after_label": labels[row["end"] + 1],
                }
            )


def render_latex_table(families: Sequence[dict[str, Any]], q: float, min_effect: float) -> str:
    """Render a manuscript-style tabularx fragment: events and BH-significant f&r events."""
    lines = [
        "% Generated by analysis/fr_event_tests.py; do not edit by hand.",
        f"% BH within each row at q={q:g}; events are bracketed zero runs.",
        r"\begin{tabularx}{\linewidth}{L{1.2cm} YYY}",
        r"    Model & Dataset & Events & Sig.\ f\&r \\",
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
            summary = family["summary"]
            dataset = DATASET_LABELS.get(family["dataset_key"], family["dataset_key"])
            shown_model = (
                rf"\multirow{{{len(model_families)}}}{{*}}{{{model}}}" if row_index == 0 else ""
            )
            lines.append(
                f"    {shown_model} & {dataset} & {summary['events']} & "
                f"{summary['sig_event']} \\\\"
            )
    lines += [r"\end{tabularx}", ""]
    return "\n".join(lines)


def run(
    trends: Sequence[Path],
    output_dir: Path,
    q: float,
    alpha: float,
    min_effect: float,
    exclude_greedy: bool,
) -> dict[str, Any]:
    """Run the per-event analysis for each trend and write all artifacts."""
    families: list[dict[str, Any]] = []
    for trend_path in trends:
        with trend_path.open("r", encoding="utf-8") as stream:
            trend = json.load(stream)
        labels = list(trend["checkpoint_labels"])
        transitions = list(trend["transition_labels"])
        trend_counts = load_trend_counts(trend_path)
        if exclude_greedy:
            counts, with_greedy, k = load_counts_without_greedy(trend_path)
            if not np.array_equal(with_greedy, trend_counts.counts):
                raise ValueError(f"{trend_path}: raw recount disagrees with trend.json")
        else:
            counts, k = trend_counts.counts, trend_counts.samples_per_question
        rows = analyze_events(extract_events(counts, k), q, alpha, min_effect)
        model_key, dataset_key = _family_label(trend_path)
        families.append(
            {
                "model_key": model_key,
                "dataset_key": dataset_key,
                "trend": str(trend_path),
                "k": k,
                "rows": rows,
                "labels": labels,
                "summary": summarize(rows, counts.shape[0], transitions),
            }
        )

    all_rows = [row for family in families for row in family["rows"]]
    pooled = benjamini_hochberg([row["p_event"] for row in all_rows])
    for row, value in zip(all_rows, pooled):
        row["q_event_pooled"] = value
        row["sig_event_pooled"] = value <= q

    for family in families:
        family["summary"]["sig_event_pooled"] = sum(
            1 for row in family["rows"] if row["sig_event_pooled"]
        )
        write_events_csv(
            output_dir / family["model_key"] / family["dataset_key"] / "events.csv",
            family["rows"],
            family["labels"],
        )

    artifact = {
        "analysis": "per_event_forget_reappear_fisher_bh",
        "parameters": {
            "q": q,
            "alpha_for_c_min": alpha,
            "min_effect": min_effect,
            "exclude_greedy": exclude_greedy,
        },
        "notes": [
            "Events are maximal zero runs whose adjacent checkpoints have >=1 success.",
            "Forget/reappear: one-sided Fisher exact, neighbour count vs pooled zero trough.",
            "F&R p-value is max(p_forget, p_reappear) (intersection-union test).",
            "BH within each model x dataset; q_event_pooled is BH across all families.",
            "Events are selected on an observed zero, so tests are anti-conservative.",
            "c_min: smallest neighbour count reaching raw p <= alpha; events with "
            "min(c_before, c_after) < c_min cannot be significant at any FDR level.",
        ],
        "families": [
            {key: family[key] for key in ("model_key", "dataset_key", "trend", "k", "summary")}
            for family in families
        ],
        "pooled": {
            "events": len(all_rows),
            "sig_event": sum(1 for row in all_rows if row["sig_event_pooled"]),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    (output_dir / TABLE_NAME).write_text(
        render_latex_table(families, q, min_effect), encoding="utf-8"
    )
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trends", nargs="+", type=Path, default=list(DEFAULT_TRENDS))
    parser.add_argument("--q", type=float, default=DEFAULT_Q, help="BH FDR level.")
    parser.add_argument(
        "--alpha", type=float, default=DEFAULT_ALPHA,
        help="Raw p threshold used to define the minimum detectable neighbour count.",
    )
    parser.add_argument(
        "--min-effect", type=float, default=DEFAULT_MIN_EFFECT,
        help="Minimum neighbour success rate (both sides) for the effect-filtered count.",
    )
    parser.add_argument(
        "--exclude-greedy", action="store_true",
        help="Recount from raw checkpoint files without the greedy rollout (k-1 samples).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or (
        DEFAULT_NO_GREEDY_OUTPUT_DIRECTORY if args.exclude_greedy else DEFAULT_OUTPUT_DIRECTORY
    )
    artifact = run(args.trends, output_dir, args.q, args.alpha, args.min_effect, args.exclude_greedy)
    for family in artifact["families"]:
        s = family["summary"]
        print(
            f"{family['model_key']}/{family['dataset_key']} k={family['k']}: "
            f"events={s['events']} untestable={100 * s['untestable_fraction']:.1f}% "
            f"forget={s['sig_forget']} reappear={s['sig_reappear']} "
            f"F&R={s['sig_event']} F&R+effect={s['sig_event_effect']} "
            f"pooled={s['sig_event_pooled']}"
        )
    print(f"Pooled: {artifact['pooled']}")
    print(f"Wrote {output_dir}")


if __name__ == "__main__":
    main()
