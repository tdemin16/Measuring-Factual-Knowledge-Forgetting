"""Summarize targeted exact-match audits and render a reviewer report.

This module is intentionally independent of model and judge execution. It
accepts selected, deduplicated occurrence records plus their completed labels,
so it can be called after every resume step and during mocked tests.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


LABELS = ("equivalent", "not_equivalent", "ambiguous")
GLOBAL_RATE = 0.034
WILSON_Z_95 = 1.959963984540054
COHORT_TITLES = {
    "forgotten_facts": "Forgotten facts",
    "forget_and_reappear": "Forget-and-reappear events",
}
LIMITATIONS = [
    "Rates weight sampled answers equally and include ambiguous judgments in the denominator.",
    "Each cohort is sampled independently. An answer can belong to both cohorts.",
    "Corrections refer to the sampled answers at each checkpoint.",
]


def wilson_interval(successes: int, denominator: int) -> dict[str, float] | None:
    """Return a two-sided 95% Wilson score interval, or ``None`` at n=0."""
    if (
        not isinstance(successes, int)
        or not isinstance(denominator, int)
        or isinstance(successes, bool)
        or isinstance(denominator, bool)
    ):
        raise ValueError("successes and denominator must be integers")
    if successes < 0 or denominator < 0 or successes > denominator:
        raise ValueError("require 0 <= successes <= denominator")
    if denominator == 0:
        return None

    proportion = successes / denominator
    z_squared = WILSON_Z_95**2
    scale = 1 + z_squared / denominator
    center = (proportion + z_squared / (2 * denominator)) / scale
    margin = (
        WILSON_Z_95
        * math.sqrt(
            proportion * (1 - proportion) / denominator
            + z_squared / (4 * denominator**2)
        )
        / scale
    )
    return {"lower": max(0.0, center - margin), "upper": min(1.0, center + margin)}


def _memberships(record: Mapping[str, Any]) -> list[str]:
    value = record.get("cohort_memberships")
    if value is None:
        value = record.get("cohorts", record.get("memberships", ()))
    if isinstance(value, str):
        return [value]
    if not isinstance(value, Sequence):
        return []
    return list(dict.fromkeys(str(item) for item in value))


def _normalize_judgments(
    judgments: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    if isinstance(judgments, Mapping):
        items = judgments.items()
    else:
        items = ((row.get("id"), row) for row in judgments)
    normalized: dict[str, str] = {}
    for record_id, value in items:
        if record_id is None:
            continue
        label = value.get("label") if isinstance(value, Mapping) else value
        if label not in LABELS:
            raise ValueError(f"invalid judgment label for {record_id!r}: {label!r}")
        normalized[str(record_id)] = str(label)
    return normalized


def _summary_for_records(
    records: Sequence[Mapping[str, Any]], judgments: Mapping[str, str]
) -> dict[str, Any]:
    counts = Counter(
        judgments[str(record["id"])]
        for record in records
        if str(record.get("id")) in judgments
    )
    completed = sum(counts.values())
    equivalent = counts["equivalent"]
    interval = wilson_interval(equivalent, completed)
    return {
        "sampled": len(records),
        "completed": completed,
        "pending": len(records) - completed,
        "label_counts": {label: counts[label] for label in LABELS},
        "equivalent_count": equivalent,
        "equivalent_rate": equivalent / completed if completed else None,
        "equivalent_rate_denominator": "completed judgments",
        "wilson_95": interval,
        "ambiguous_count": counts["ambiguous"],
        "ambiguous_rate": counts["ambiguous"] / completed if completed else None,
        "ambiguous_rate_denominator": "completed judgments",
        "denominator_includes_ambiguous": True,
    }


def _cohort_records(
    records: Sequence[Mapping[str, Any]], cohort: str
) -> list[Mapping[str, Any]]:
    return [record for record in records if cohort in _memberships(record)]


def _cohort_title(cohort: str) -> str:
    return COHORT_TITLES.get(cohort, cohort.replace("_", " ").capitalize())


def _metadata_sample_size(metadata: Mapping[str, Any] | None) -> int | None:
    if not isinstance(metadata, Mapping):
        return None
    for field in ("sample_size", "selected_count", "sampled"):
        value = metadata.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _breakdown(
    records: Sequence[Mapping[str, Any]],
    judgments: Mapping[str, str],
    key_fn: Any,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        key = key_fn(record)
        if key is not None:
            groups[str(key)].append(record)
    result = {}
    for key in sorted(groups):
        group = groups[key]
        summary = _summary_for_records(group, judgments)
        summary["model"] = str(group[0].get("model", ""))
        summary["dataset"] = str(group[0].get("dataset", ""))
        result[key] = summary
    return result


def _model_dataset_key(record: Mapping[str, Any]) -> str:
    return f"{record.get('model', 'unknown')} / {record.get('dataset', 'unknown')}"


def _fact_identity(record: Mapping[str, Any]) -> str:
    for field in ("fact_id", "source_sample_id", "sample_id", "sample_index"):
        if record.get(field) is not None:
            return str(record[field])
    return str(record.get("id", "unknown"))


def _observed_corrections(
    records: Sequence[Mapping[str, Any]], judgments: Mapping[str, str]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        key = (
            str(record.get("model", "")),
            str(record.get("dataset", "")),
            _fact_identity(record),
            str(record.get("checkpoint", record.get("checkpoint_id", ""))),
            str(record.get("event_id", record.get("interval_id", ""))),
            str(record.get("interval_start_checkpoint", "")),
            str(record.get("interval_end_checkpoint", "")),
        )
        groups[key].append(record)

    corrections = []
    for key in sorted(groups):
        group = groups[key]
        equivalent_records = [
            record
            for record in group
            if judgments.get(str(record.get("id"))) == "equivalent"
        ]
        if not equivalent_records:
            continue
        cohort_names = sorted(
            {
                cohort
                for record in equivalent_records
                for cohort in _memberships(record)
            }
        )
        corrections.append(
            {
                "model": key[0],
                "dataset": key[1],
                "fact_id": key[2],
                "checkpoint": key[3] or None,
                "event_id": key[4] or None,
                "interval_start_checkpoint": key[5] or None,
                "interval_end_checkpoint": key[6] or None,
                "cohorts": cohort_names,
                "question": group[0].get("question"),
                "sampled_occurrences": len(group),
                "completed_judgments": sum(
                    str(record.get("id")) in judgments for record in group
                ),
                "observed_equivalent_answers": len(equivalent_records),
                "occurrence_ids": sorted(
                    str(record["id"]) for record in equivalent_records
                ),
            }
        )
    return corrections


def _inferred_execution_status(
    reconciliation: Mapping[str, Any], status: Any
) -> Any:
    if isinstance(status, str):
        return status
    if isinstance(status, Mapping):
        for field in ("execution_status", "status", "state"):
            value = status.get(field)
            if isinstance(value, str):
                return value
    return "complete" if reconciliation["complete"] else "in_progress"


def build_summary(
    records: Sequence[Mapping[str, Any]],
    cohort_meta: Mapping[str, Mapping[str, Any]],
    judgments: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    status: Any = None,
    provenance: Any = None,
) -> dict[str, Any]:
    """Build auditable cohort and descriptive breakdown statistics.

    ``records`` are deduplicated selected occurrences. Each occurrence carries
    an ``id`` and a ``cohort_memberships`` list; one label can therefore count
    toward multiple independent cohort samples while being judged once.
    """
    normalized_judgments = _normalize_judgments(judgments)
    if any(
        not isinstance(record.get("id"), str) or not record["id"]
        for record in records
    ):
        raise ValueError("each selected occurrence must have a non-empty string id")
    occurrence_ids = [str(record.get("id")) for record in records]
    if len(set(occurrence_ids)) != len(occurrence_ids):
        raise ValueError("records must contain one row per unique occurrence id")
    known_ids = set(occurrence_ids)
    extra_ids = sorted(set(normalized_judgments) - known_ids)
    if extra_ids:
        raise ValueError(f"judgments contain unknown occurrence IDs: {extra_ids[:3]}")

    cohort_names = sorted(
        set(str(name) for name in cohort_meta)
        | {name for record in records for name in _memberships(record)}
    )
    cohort_summaries: dict[str, dict[str, Any]] = {}
    model_dataset_breakdown: dict[str, dict[str, Any]] = {}
    reconciliation_by_cohort: dict[str, dict[str, Any]] = {}

    for cohort in cohort_names:
        cohort_rows = _cohort_records(records, cohort)
        raw_meta = cohort_meta.get(cohort, {})
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        sampled_summary = _summary_for_records(cohort_rows, normalized_judgments)
        expected_sampled = _metadata_sample_size(meta)
        selection_reconciles = (
            expected_sampled is None or expected_sampled == len(cohort_rows)
        )
        rate = sampled_summary["equivalent_rate"]
        difference = rate - GLOBAL_RATE if rate is not None else None
        sampled_summary.update(
            {
                "title": _cohort_title(cohort),
                "pool_size": meta.get("pool_size"),
                "expected_sampled": expected_sampled,
                "selection_reconciles": selection_reconciles,
                "seed": meta.get("seed"),
                "comparison_to_global_3_4_percent": {
                    "global_rate": GLOBAL_RATE,
                    "difference_percentage_points": (
                        difference * 100 if difference is not None else None
                    ),
                    "interpretation": "descriptive comparison; samples are not pooled",
                },
            }
        )
        cohort_summaries[cohort] = sampled_summary
        model_dataset_breakdown[cohort] = _breakdown(
            cohort_rows, normalized_judgments, _model_dataset_key
        )
        reconciliation_by_cohort[cohort] = {
            "sampled": len(cohort_rows),
            "expected_sampled": expected_sampled,
            "selection_reconciles": selection_reconciles,
            "completed": sampled_summary["completed"],
            "pending": sampled_summary["pending"],
            "complete": sampled_summary["pending"] == 0 and selection_reconciles,
        }

    pending_unique = len(records) - len(normalized_judgments)
    selection_complete = bool(cohort_names) and all(
        row["selection_reconciles"] for row in reconciliation_by_cohort.values()
    )
    complete = pending_unique == 0 and selection_complete
    reconciliation = {
        "selected_unique_occurrences": len(records),
        "completed_unique_occurrences": len(normalized_judgments),
        "pending_unique_occurrences": pending_unique,
        "selection_reconciles": selection_complete,
        "complete": complete,
        "by_cohort": reconciliation_by_cohort,
    }

    result: dict[str, Any] = {
        "schema_version": 1,
        "execution_status": _inferred_execution_status(reconciliation, status),
        "complete": complete,
        "reconciliation": reconciliation,
        "cohorts": cohort_summaries,
        "model_dataset_breakdown": model_dataset_breakdown,
        "global_comparison": {
            "previous_global_rate": GLOBAL_RATE,
            "previous_global_rate_percent": GLOBAL_RATE * 100,
            "cohort_differences_percentage_points": {
                cohort: summary["comparison_to_global_3_4_percent"][
                    "difference_percentage_points"
                ]
                for cohort, summary in cohort_summaries.items()
            },
            "pooled_rate_reported": False,
        },
        "observed_corrections": _observed_corrections(
            records, normalized_judgments
        ),
        "limitations": list(LIMITATIONS),
    }
    if provenance is not None:
        result["provenance"] = provenance
    if status is not None:
        result["workflow_status"] = status
    return result


def _markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _percent(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100 * float(value):.1f}%"


def _interval(value: Any) -> str:
    if not isinstance(value, Mapping):
        return "—"
    return f"[{_percent(value['lower'])}, {_percent(value['upper'])}]"


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    rendered = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    rendered.extend(
        "| " + " | ".join(_markdown_cell(value) for value in row) + " |"
        for row in rows
    )
    return rendered


def _render_pilot_estimate(estimate: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Pilot token estimate",
        "",
        f"Pilot requests: **{estimate.get('pilot_size', '—')}**; total requests: **{estimate.get('total_requests', '—')}**; pending after pilot: **{estimate.get('pending_requests', '—')}**.",
        "",
    ]
    per_request = estimate.get("per_request", {})
    extrapolated_all = estimate.get("extrapolated_all_requests", {})
    extrapolated_pending = estimate.get("extrapolated_pending_requests", {})
    metric_labels = (
        ("input_tokens", "Input tokens"),
        ("cached_input_tokens", "Cached input tokens"),
        ("output_tokens", "Output tokens"),
        ("reasoning_output_tokens", "Reasoning output tokens"),
        ("total_tokens", "Total processed tokens"),
    )
    rows = []
    for key, label in metric_labels:
        stats = per_request.get(key, {})
        mean = stats.get("mean")
        rows.append(
            [
                label,
                f"{float(mean):.1f}" if isinstance(mean, (int, float)) else "—",
                _rounded_integer(extrapolated_all.get(key)),
                _rounded_integer(extrapolated_pending.get(key)),
            ]
        )
    lines.extend(
        _table(
            ["Metric", "Observed mean / request", "Estimated all requests", "Estimated pending requests"],
            rows,
        )
    )
    note = estimate.get("note")
    if note:
        lines.extend(["", str(note)])
    lines.append("")
    return lines


def _rounded_integer(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{round(value):,}"


def _flatten_exclusions(value: Any, category: str | None = None) -> list[dict[str, Any]]:
    """Normalize manifest exclusions without inferring counts from descriptions."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        flattened = []
        for item in value:
            flattened.extend(_flatten_exclusions(item, category))
        return flattened
    if isinstance(value, Mapping):
        row_fields = {
            "cohort", "cohort_name", "model", "dataset", "reason", "reason_code",
            "source_path",
            "sample_index", "attempt_index", "excluded_count", "missing_answer_count",
        }
        if row_fields.intersection(value):
            item = dict(value)
            if category and not any(item.get(key) for key in ("reason", "reason_code", "category")):
                item["reason"] = category
            return [item]
        flattened = []
        for key, child in value.items():
            flattened.extend(_flatten_exclusions(child, str(key).replace("_", " ")))
        return flattened
    if category:
        return [{"reason": category, "detail": value}]
    return []


def _known_exclusion_count(item: Mapping[str, Any]) -> int | None:
    for field in (
        "excluded_occurrences",
        "excluded_count",
        "missing_answer_count",
        "occurrence_count",
        "attempt_count",
        "answer_count",
        "count",
    ):
        value = item.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _known_requested_count(item: Mapping[str, Any]) -> int | None:
    value = item.get("requested_occurrences")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _manifest_coverage(summary: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any] | None:
    manifest = context.get("manifest")
    if not isinstance(manifest, Mapping):
        return None
    selection = manifest.get("cohort_selection", {})
    if not isinstance(selection, Mapping):
        selection = {}
    cohort_coverage_snapshot = selection.get("coverage", {})
    exclusions = selection.get("exclusions", [])
    if not isinstance(exclusions, (Mapping, Sequence)) or isinstance(
        exclusions, (str, bytes)
    ):
        exclusions = []
    exclusion_rows = _flatten_exclusions(exclusions)

    grouped: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for item in exclusion_rows:
        cohort = str(item.get("cohort", item.get("cohort_name", "unspecified")))
        model = str(item.get("model", "unspecified"))
        dataset = str(item.get("dataset", "unspecified"))
        reason = str(item.get("reason", item.get("reason_code", item.get("category", "unspecified"))))
        scope = str(item.get("scope", "unspecified"))
        key = (cohort, model, dataset, scope, reason)
        aggregate = grouped.setdefault(
            key,
            {
                "cohort": cohort,
                "model": model,
                "dataset": dataset,
                "scope": scope,
                "reason": reason,
                "exclusion_entries": 0,
                "known_requested_occurrences": 0,
                "all_requested_counts_known": True,
                "known_excluded_occurrences": 0,
                "all_counts_known": True,
            },
        )
        aggregate["exclusion_entries"] += 1
        requested_count = _known_requested_count(item)
        if requested_count is None:
            aggregate["all_requested_counts_known"] = False
        else:
            aggregate["known_requested_occurrences"] += requested_count
        count = _known_exclusion_count(item)
        if count is None:
            aggregate["all_counts_known"] = False
        else:
            aggregate["known_excluded_occurrences"] += count

    exclusions_by_coverage = []
    for key in sorted(grouped):
        aggregate = grouped[key]
        if not aggregate.pop("all_counts_known"):
            aggregate["known_excluded_occurrences"] = None
        if not aggregate.pop("all_requested_counts_known"):
            aggregate["known_requested_occurrences"] = None
        exclusions_by_coverage.append(aggregate)

    cohort_coverage = []
    for cohort, result in summary.get("cohorts", {}).items():
        cohort_coverage.append(
            {
                "cohort": cohort,
                "pool_size": result.get("pool_size"),
                "sampled": result.get("sampled"),
                "completed_unique_judgments_in_cohort": result.get("completed"),
                "pending_selected_occurrences": result.get("pending"),
            }
        )
    omitted_markers = ("missing", "omit", "no answer", "incomplete", "excluded", "unavailable")
    omitted_populations = [
        item
        for item in exclusions_by_coverage
        if any(marker in item["reason"].lower() for marker in omitted_markers)
    ]
    cohort_coverage_rows = []
    model_dataset_coverage_rows = []
    if isinstance(cohort_coverage_snapshot, Mapping):
        for cohort, coverage in sorted(cohort_coverage_snapshot.items()):
            if not isinstance(coverage, Mapping):
                continue
            cohort_coverage_rows.append(
                {
                    "cohort": str(cohort),
                    "requested_rejected_occurrences": coverage.get(
                        "requested_rejected_occurrences"
                    ),
                    "answer_bearing_eligible_occurrences": coverage.get(
                        "answer_bearing_eligible_occurrences"
                    ),
                    "unavailable_or_ineligible_occurrences": coverage.get(
                        "unavailable_or_ineligible_occurrences"
                    ),
                }
            )
            by_model_dataset = coverage.get("by_model_dataset", {})
            if isinstance(by_model_dataset, Mapping):
                for pair, pair_coverage in sorted(by_model_dataset.items()):
                    if not isinstance(pair_coverage, Mapping):
                        continue
                    row = {
                        "cohort": str(cohort),
                        "model_dataset": str(pair),
                        **{
                            field: pair_coverage.get(field)
                            for field in (
                                "fact_count",
                                "certified_fact_count",
                                "certified_loss_fact_count",
                                "event_count",
                                "qualifying_event_count",
                                "qualifying_zero_checkpoint_count",
                                "checkpoint_count",
                                "trajectory_count",
                                "requested_rejected_occurrences",
                                "answer_bearing_eligible_occurrences",
                                "unavailable_or_ineligible_occurrences",
                                "forgotten_facts_requested_rejected_occurrences",
                                "forgotten_facts_answer_bearing_eligible_occurrences",
                                "forgotten_facts_unavailable_or_ineligible_occurrences",
                                "missing_occurrences",
                                "available_occurrences",
                            )
                            if field in pair_coverage
                        },
                    }
                    if pair_coverage.get("model") is not None or pair_coverage.get("dataset") is not None:
                        row["model_dataset"] = (
                            f"{pair_coverage.get('model', '')} / "
                            f"{pair_coverage.get('dataset', '')}"
                        ).strip(" / ")
                    model_dataset_coverage_rows.append(row)
    return {
        "manifest_snapshot_available": True,
        "source_hash_count": len(manifest.get("source_hashes", {}))
        if isinstance(manifest.get("source_hashes"), Mapping)
        else len(selection.get("source_hashes", {}))
        if isinstance(selection.get("source_hashes"), Mapping)
        else 0,
        "cohort_coverage": cohort_coverage,
        "manifest_cohort_coverage": cohort_coverage_rows,
        "manifest_model_dataset_coverage": model_dataset_coverage_rows,
        "exclusion_entry_count": len(exclusion_rows),
        "cohort_pools_may_overlap": True,
        "exclusion_counts_are_not_pooled": True,
        "exclusions_by_cohort_model_dataset_reason": exclusions_by_coverage,
        "omitted_missing_answer_populations": omitted_populations,
        "raw_exclusions": exclusion_rows,
    }


def _summary_with_manifest_coverage(
    summary: Mapping[str, Any], context: Mapping[str, Any] | None
) -> dict[str, Any]:
    result = dict(summary)
    if context:
        coverage = _manifest_coverage(result, context)
        if coverage is not None:
            result["source_coverage"] = coverage
            if isinstance(summary, dict):
                summary["source_coverage"] = coverage
    return result


def render_reviewer_report(
    summary: Mapping[str, Any], context: Mapping[str, Any] | None = None
) -> str:
    """Render concise reviewer-facing cohort results and limitations."""
    context = context or {}
    summary = _summary_with_manifest_coverage(summary, context)
    reconciliation = summary["reconciliation"]
    lines = [
        "# Targeted exact-match audit",
        "",
        f"Execution status: **{summary.get('execution_status', 'unknown')}**. "
        f"Unique selected occurrences judged: **{reconciliation['completed_unique_occurrences']} / "
        f"{reconciliation['selected_unique_occurrences']}**; pending: **{reconciliation['pending_unique_occurrences']}**.",
        "Sample selection reconciliation: **"
        + (
            "matches cohort targets"
            if reconciliation["selection_reconciles"]
            else "does not match cohort targets"
        )
        + "**.",
    ]
    if context.get("run_directory"):
        lines.append(f"Run directory: `{_markdown_cell(context['run_directory'])}`.")
    token_estimate = context.get("token_estimate")
    if isinstance(token_estimate, Mapping):
        lines.extend(["", *_render_pilot_estimate(token_estimate)])
    source_coverage = summary.get("source_coverage")
    if isinstance(source_coverage, Mapping):
        lines.extend(
            [
                "",
                "## Source coverage",
                "",
                "The tables show how many rejected answers met the sampling criteria for each cohort.",
                "",
            ]
        )
        cohort_coverage = source_coverage.get("manifest_cohort_coverage", [])
        if cohort_coverage:
            lines.extend(["### Cohort source coverage", ""])
            lines.extend(
                _table(
                    [
                        "Cohort",
                        "Rejected occurrences requested",
                        "Answer-bearing eligible",
                        "Unavailable / ineligible",
                    ],
                    [
                        [
                            _cohort_title(item["cohort"]),
                            item.get("requested_rejected_occurrences", "—"),
                            item.get("answer_bearing_eligible_occurrences", "—"),
                            item.get("unavailable_or_ineligible_occurrences", "—"),
                        ]
                        for item in cohort_coverage
                    ],
                )
            )
            lines.append("")

        model_coverage = source_coverage.get("manifest_model_dataset_coverage", [])
        if model_coverage:
            lines.extend(["### Model–dataset source coverage", ""])
            fields = (
                ("certified_fact_count", "Certified facts"),
                ("certified_loss_fact_count", "Certified loss facts"),
                ("fact_count", "Facts"),
                ("event_count", "Events"),
                ("qualifying_event_count", "Qualifying events"),
                ("qualifying_zero_checkpoint_count", "Zero checkpoints in events"),
                ("checkpoint_count", "Checkpoints"),
                ("trajectory_count", "Trajectories"),
                ("requested_rejected_occurrences", "Rejected requested"),
                ("answer_bearing_eligible_occurrences", "Answer-bearing eligible"),
                ("unavailable_or_ineligible_occurrences", "Unavailable / ineligible"),
                ("forgotten_facts_requested_rejected_occurrences", "Forgotten requested"),
                ("forgotten_facts_answer_bearing_eligible_occurrences", "Forgotten eligible"),
                ("forgotten_facts_unavailable_or_ineligible_occurrences", "Forgotten unavailable"),
                ("missing_occurrences", "Missing occurrences"),
                ("available_occurrences", "Available occurrences"),
            )
            present_fields = [
                (field, label)
                for field, label in fields
                if any(field in item for item in model_coverage)
            ]
            lines.extend(
                _table(
                    ["Cohort", "Model / dataset", *(label for _, label in present_fields)],
                    [
                        [
                            _cohort_title(item["cohort"]),
                            item["model_dataset"],
                            *(item.get(field, "—") for field, _ in present_fields),
                        ]
                        for item in model_coverage
                    ],
                )
            )
            lines.append("")

        exclusions = source_coverage.get(
            "exclusions_by_cohort_model_dataset_reason", []
        )
        lines.extend(["### Source exclusions", ""])
        if exclusions:
            lines.extend(
                _table(
                    [
                        "Cohort",
                        "Model",
                        "Dataset",
                        "Scope",
                        "Recorded reason",
                        "Exclusion entries",
                        "Known requested occurrences",
                        "Known excluded occurrences",
                    ],
                    [
                        [
                            _cohort_title(item["cohort"]),
                            item["model"],
                            item["dataset"],
                            item["scope"],
                            item["reason"],
                            item["exclusion_entries"],
                            item["known_requested_occurrences"]
                            if item["known_requested_occurrences"] is not None
                            else "not quantified",
                            item["known_excluded_occurrences"]
                            if item["known_excluded_occurrences"] is not None
                            else "not quantified",
                        ]
                        for item in exclusions
                    ],
                )
            )
        else:
            lines.append("No source exclusions were recorded in the manifest snapshot.")
        lines.append("")
    lines.extend(
        [
            "",
            "## Cohort results",
            "",
            "Equivalent answers are divided by completed judgments. The denominator includes ambiguous labels.",
            "",
        ]
    )
    rows = []
    for cohort, result in summary["cohorts"].items():
        equivalent = result["equivalent_count"]
        completed = result["completed"]
        expected_sampled = result["expected_sampled"]
        if expected_sampled is None:
            expected_sampled = result["sampled"]
        rows.append(
            [
                result["title"],
                result.get("pool_size") if result.get("pool_size") is not None else "—",
                f"{result['sampled']} / {expected_sampled}",
                "yes" if result["selection_reconciles"] else "NO",
                f"{completed} / {result['sampled']}",
                f"{equivalent} / {completed}",
                _percent(result["equivalent_rate"]),
                _interval(result["wilson_95"]),
                f"{result['ambiguous_count']} / {completed} ({_percent(result['ambiguous_rate'])})",
                (
                    f"{result['comparison_to_global_3_4_percent']['difference_percentage_points']:+.1f} pp"
                    if result["comparison_to_global_3_4_percent"]["difference_percentage_points"] is not None
                    else "—"
                ),
            ]
        )
    lines.extend(
        _table(
            [
                "Cohort",
                "Eligible pool",
                "Sampled / expected",
                "Selection match",
                "Completed / sampled",
                "Equivalent / completed",
                "Equivalent rate",
                "95% Wilson interval",
                "Ambiguous / completed",
                "Vs. global 3.4%",
            ],
            rows,
        )
    )
    lines.extend(
        [
            "",
            "The global comparison is descriptive. Cohort populations may overlap, so no pooled rate is reported.",
            "",
            "## Model–dataset breakdown",
            "",
        ]
    )
    for cohort, groups in summary["model_dataset_breakdown"].items():
        lines.extend([f"### {_cohort_title(cohort)}", ""])
        group_rows = [
            [
                key,
                result["sampled"],
                f"{result['completed']} / {result['sampled']}",
                f"{result['equivalent_count']} / {result['completed']}",
                _percent(result["equivalent_rate"]),
                _interval(result["wilson_95"]),
                f"{result['ambiguous_count']} / {result['completed']}",
            ]
            for key, result in groups.items()
        ]
        lines.extend(
            _table(
                ["Model / dataset", "Sampled", "Completed / sampled", "Equivalent / completed", "Rate", "95% Wilson interval", "Ambiguous / completed"],
                group_rows,
            )
        )
        lines.append("")

    corrections = summary.get("observed_corrections", [])
    lines.extend(["## Observed corrections", ""])
    if corrections:
        lines.append(
            "Each row contains at least one sampled answer that the judge marked as equivalent."
        )
        lines.append("")
        correction_rows = [
            [
                item["model"],
                item["dataset"],
                item["fact_id"],
                item["checkpoint"] or "—",
                " / ".join(
                    value
                    for value in (
                        item["event_id"] or "",
                        item["interval_start_checkpoint"] or "",
                        item["interval_end_checkpoint"] or "",
                    )
                    if value
                )
                or "—",
                f"{item['observed_equivalent_answers']} / {item['sampled_occurrences']}",
                ", ".join(item["cohorts"]),
            ]
            for item in corrections
        ]
        lines.extend(
            _table(
                ["Model", "Dataset", "Fact ID", "Checkpoint", "Event / interval", "Equivalent / sampled", "Cohorts"],
                correction_rows,
            )
        )
    else:
        lines.append("No completed sampled judgment has revealed an observed correction so far.")
    lines.extend(["", "## How rates are calculated", ""])
    lines.extend(f"- {limitation}" for limitation in summary.get("limitations", LIMITATIONS))
    lines.append("")
    return "\n".join(lines)


def write_reports(
    run_dir: Path,
    summary: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write the machine-readable summary and reviewer-facing Markdown report."""
    run_dir = Path(run_dir)
    summary_path = run_dir / "targeted_exact_match_summary.json"
    report_path = run_dir / "reviewer_report.md"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = _summary_with_manifest_coverage(summary, context)
    _atomic_write(
        summary_path,
        json.dumps(summary_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    _atomic_write(
        report_path, render_reviewer_report(summary_payload, context=context)
    )
    return summary_path, report_path


def _atomic_write(path: Path, text: str) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
