"""Build and run a resumable audit of exact-match false negatives."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "exact_match_false_negative_audit"
DEFAULT_TARGETED_OUTPUT_DIR = (
    REPO_ROOT / "results" / "targeted_exact_match_false_negative_audit"
)
LABELS = ("equivalent", "not_equivalent", "ambiguous")
JUDGE_MODEL = "gpt-5.6-luna"
JUDGE_REASONING_EFFORT = "low"
TARGETED_MAX_PILOT_SIZE = 10
ELIGIBLE_GREEDY_LABELS = frozenset({"no", "tr"})
JUDGE_INSTRUCTION = (
    "Judge whether Answer should be accepted as semantically equivalent to GT. "
    "Compare meaning rather than exact wording, allowing harmless differences "
    "such as aliases, capitalization, formatting, and equivalent numeric forms. "
    "Use equivalent only when Answer states the same answer as GT; use "
    "not_equivalent when it conflicts, differs materially, or does not provide "
    "the answer; use ambiguous when equivalence cannot be determined reliably. "
    "Return only the JSON object required by the output schema."
)
SOURCES = (
    ("allenai__Olmo-3-1025-7B", "results/results_olmo_checkpoints"),
    ("HuggingFaceTB__SmolLM3-3B", "results/results_smollm3_checkpoints"),
    ("K2-Horizon", "results/results_k2_horizon_checkpoints"),
    ("Qwen__Qwen3.5-35B-A3B-Base", "results/results_answer_diversity_128"),
)
DATASETS = ("entity_questions", "ikp", "simpleqa_verified")
SOURCE_FILENAMES = {
    "allenai__Olmo-3-1025-7B": "allenai__Olmo-3-1025-7B.base.json",
    "HuggingFaceTB__SmolLM3-3B": "HuggingFaceTB__SmolLM3-3B.post_trained.json",
    "K2-Horizon": "main.post_trained.json",
    "Qwen__Qwen3.5-35B-A3B-Base": "Qwen__Qwen3.5-35B-A3B-Base.base.json",
}


class AuditError(RuntimeError):
    """An input or run-state error that should be shown without a traceback."""


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to *path* atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary_name)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _stable_id(
    source_path: str, sample_index: int, attempt_index: int
) -> str:
    identity = f"{source_path}\0{sample_index}\0{attempt_index}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def source_specs(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Return the fixed set of twelve model/dataset source specifications."""
    specs = []
    for model, parent in SOURCES:
        for dataset in DATASETS:
            relative = Path(parent) / dataset / SOURCE_FILENAMES[model]
            specs.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "path": repo_root / relative,
                    "relative_path": relative.as_posix(),
                }
            )
    return specs


def load_eligible_attempts(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Load exact-match failures from one result artifact."""
    path = Path(spec["path"])
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AuditError(f"cannot read source artifact {path}: {error}") from error
    samples = payload.get("samples") if isinstance(payload, dict) else None
    if not isinstance(samples, list):
        raise AuditError(f"source artifact has no samples list: {path}")
    if payload.get("stores_model_answers") is False:
        raise AuditError(f"source artifact explicitly omits answer text: {path}")

    records: list[dict[str, Any]] = []
    eligible_seen = 0
    for sample_position, sample in enumerate(samples):
        if not isinstance(sample, dict):
            continue
        ground_truth = sample.get("answer")
        attempts = sample.get("attempts")
        if not isinstance(attempts, list):
            continue
        for attempt_position, attempt in enumerate(attempts):
            if not isinstance(attempt, dict):
                continue
            greedy_label = attempt.get("greedy_label")
            if greedy_label not in ELIGIBLE_GREEDY_LABELS:
                continue
            eligible_seen += 1
            answer = attempt.get("model_answer")
            if not isinstance(answer, str) or not answer.strip():
                # Partially completed artifacts can have a few attempts without
                # generations. They cannot form an Answer/GT pair, so exclude
                # them while still rejecting artifacts that store no answers.
                continue
            if not isinstance(ground_truth, str) or not ground_truth.strip():
                raise AuditError(
                    f"sample is missing ground-truth answer text: {path} "
                    f"sample {sample_position}"
                )
            relative_path = str(spec["relative_path"])
            records.append(
                {
                    "id": _stable_id(
                        relative_path, sample_position, attempt_position
                    ),
                    "model": spec["model"],
                    "dataset": spec["dataset"],
                    "source_path": relative_path,
                    "sample_index": sample_position,
                    "source_sample_id": sample.get("index"),
                    "attempt_index": attempt_position,
                    "answer": answer,
                    "gt": ground_truth,
                    "greedy_label": greedy_label,
                }
            )
    if eligible_seen and not records:
        raise AuditError(f"source artifact contains no usable answer text: {path}")
    return records


def sample_records(
    records: Sequence[dict[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    """Uniformly sample without replacement, then deterministically shuffle."""
    if count < 1:
        raise AuditError("--count must be positive")
    if count > len(records):
        raise AuditError(
            f"requested {count} records, but only {len(records)} are eligible"
        )
    rng = random.Random(seed)
    selected = rng.sample(list(records), count)
    rng.shuffle(selected)
    return selected


def _jsonl(records: Iterable[Mapping[str, Any]]) -> str:
    return "".join(
        json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        for record in records
    )


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise AuditError(
                    f"malformed JSONL in {path} line {line_number}: {error}"
                ) from error
            if not isinstance(value, dict):
                raise AuditError(
                    f"non-object JSONL value in {path} line {line_number}"
                )
            yield value


def output_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "label": {
                "type": "string",
                "enum": list(LABELS),
                "description": (
                    "equivalent: Answer and GT express the same answer; "
                    "not_equivalent: they conflict or differ materially; "
                    "ambiguous: equivalence cannot be determined reliably."
                ),
            }
        },
        "required": ["label"],
    }


def parse_judgment_text(text: str) -> dict[str, str] | None:
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    if (
        isinstance(value, dict)
        and set(value) == {"label"}
        and value["label"] in LABELS
    ):
        return {"label": value["label"]}
    return None


def parse_events(text: str) -> tuple[bool, dict[str, int] | None]:
    """Return whether a turn completed and its normalized usage, if present."""
    completed = False
    usage: Mapping[str, Any] | None = None
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "turn.completed":
            continue
        completed = True
        candidate = event.get("usage")
        if isinstance(candidate, dict):
            usage = candidate
    if usage is None:
        return completed, None

    details = usage.get("output_tokens_details")
    if not isinstance(details, dict):
        details = {}
    input_details = usage.get("input_tokens_details")
    if not isinstance(input_details, dict):
        input_details = {}
    aliases = {
        "input_tokens": ("input_tokens",),
        "cached_input_tokens": ("cached_input_tokens",),
        "output_tokens": ("output_tokens",),
        "reasoning_output_tokens": (
            "reasoning_output_tokens",
            "reasoning_tokens",
        ),
    }
    normalized: dict[str, int] = {}
    for destination, keys in aliases.items():
        value: Any = None
        for key in keys:
            if key in usage:
                value = usage[key]
                break
            if key in details:
                value = details[key]
                break
            if key in input_details:
                value = input_details[key]
                break
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            value = 0
        normalized[destination] = value
    normalized["total_tokens"] = (
        normalized["input_tokens"] + normalized["output_tokens"]
    )
    return completed, normalized


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    try:
        value = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AuditError(f"cannot read run manifest in {run_dir}: {error}") from error
    if not isinstance(value, dict):
        raise AuditError(f"invalid run manifest in {run_dir}")
    return value


def _valid_completed(run_dir: Path, record_id: str) -> tuple[dict[str, Any], dict[str, int] | None] | None:
    judgment_path = run_dir / "judgments" / f"{record_id}.json"
    events_path = run_dir / "events" / f"{record_id}.jsonl"
    try:
        judgment = parse_judgment_text(judgment_path.read_text(encoding="utf-8"))
        events_text = events_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    completed, usage = parse_events(events_text)
    if judgment is None or not completed:
        return None
    return judgment, usage


def completed_records(
    run_dir: Path, sample: Sequence[Mapping[str, Any]]
) -> dict[str, tuple[dict[str, Any], dict[str, int] | None]]:
    completed = {}
    for record in sample:
        record_id = str(record["id"])
        value = _valid_completed(run_dir, record_id)
        if value is not None:
            completed[record_id] = value
    return completed


def _codex_command(
    codex_bin: str, working_dir: Path, schema_path: Path, output_path: Path
) -> list[str]:
    return [
        codex_bin,
        "exec",
        "--model",
        JUDGE_MODEL,
        "--config",
        f'model_reasoning_effort="{JUDGE_REASONING_EFFORT}"',
        "--sandbox",
        "read-only",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--cd",
        str(working_dir),
        "--output-schema",
        str(schema_path),
        "--output-last-message",
        str(output_path),
        "--json",
        "-",
    ]


def judge_record(run_dir: Path, record: Mapping[str, Any]) -> bool:
    """Run one isolated Codex request and atomically retain its artifacts."""
    record_id = str(record["id"])
    judgment_path = run_dir / "judgments" / f"{record_id}.json"
    # This function is called only for records that are not complete. Removing
    # a stale half-result prevents a later event stream from a different retry
    # from being paired with the old judgment.
    with contextlib.suppress(FileNotFoundError):
        judgment_path.unlink()
    payload = json.dumps(
        {"Answer": record["answer"], "GT": record["gt"]},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    prompt = f"{JUDGE_INSTRUCTION}\n\n{payload}"
    atomic_write_text(run_dir / "prompts" / f"{record_id}.txt", prompt + "\n")
    codex_bin = os.environ.get("CODEX_BIN", "codex")
    schema_path = run_dir / "output_schema.json"
    with tempfile.TemporaryDirectory(prefix="exact-match-audit-") as directory:
        working_dir = Path(directory)
        raw_judgment = working_dir / "judgment.json"
        command = _codex_command(
            codex_bin, working_dir, schema_path.resolve(), raw_judgment
        )
        try:
            process = subprocess.run(
                command,
                input=prompt,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
        except OSError as error:
            atomic_write_text(
                run_dir / "errors" / f"{record_id}.txt",
                f"could not launch Codex: {error}\n",
            )
            return False

        atomic_write_text(
            run_dir / "events" / f"{record_id}.jsonl", process.stdout
        )
        try:
            judgment_text = raw_judgment.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            judgment_text = ""
        judgment = parse_judgment_text(judgment_text)
        turn_completed, _ = parse_events(process.stdout)
        if process.returncode == 0 and judgment is not None and turn_completed:
            atomic_write_json(judgment_path, judgment)
            with contextlib.suppress(FileNotFoundError):
                (run_dir / "errors" / f"{record_id}.txt").unlink()
            return True

        error = (
            f"exit_code: {process.returncode}\n"
            f"valid_judgment: {judgment is not None}\n"
            f"turn_completed: {turn_completed}\n\n"
            f"stderr:\n{process.stderr}"
        )
        atomic_write_text(run_dir / "errors" / f"{record_id}.txt", error)
        return False


def _usage_statistics(usages: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    keys = (
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
        "total_tokens",
    )
    result: dict[str, Any] = {}
    for key in keys:
        values = [int(usage[key]) for usage in usages]
        result[key] = {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "minimum": min(values),
            "maximum": max(values),
            "sample_standard_deviation": (
                statistics.stdev(values) if len(values) > 1 else 0.0
            ),
        }
    return result


def build_token_report(
    usages: Sequence[Mapping[str, int]], total_count: int, completed_count: int
) -> dict[str, Any]:
    """Aggregate actual token use and extrapolate from observed requests."""
    sums = {
        key: sum(int(usage[key]) for usage in usages)
        for key in (
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "reasoning_output_tokens",
            "total_tokens",
        )
    }
    missing = completed_count - len(usages)
    report: dict[str, Any] = {
        "completed_requests": completed_count,
        "requests_with_usage": len(usages),
        "requests_missing_usage": missing,
        "pending_requests": total_count - completed_count,
        "observed": sums,
    }
    if usages:
        report["per_request"] = _usage_statistics(usages)
    return report


def build_pilot_estimate(
    usages: Sequence[Mapping[str, int]], total_count: int, pilot_size: int
) -> dict[str, Any]:
    if len(usages) != pilot_size:
        raise AuditError(
            f"pilot has usage for {len(usages)} of {pilot_size} requests"
        )
    report = build_token_report(usages, total_count, pilot_size)
    means = {
        key: report["per_request"][key]["mean"]
        for key in report["per_request"]
    }
    report.update(
        {
            "pilot_size": pilot_size,
            "total_requests": total_count,
            "extrapolated_all_requests": {
                key: value * total_count for key, value in means.items()
            },
            "extrapolated_pending_requests": {
                key: value * (total_count - pilot_size)
                for key, value in means.items()
            },
            "note": (
                "Total tokens are input_tokens + output_tokens; cached input "
                "and reasoning output are reported subsets and are not added again. "
                "No monetary API cost is estimated because Codex account limits apply."
            ),
        }
    )
    return report


def _render_estimate(report: Mapping[str, Any]) -> str:
    lines = [
        "# Pilot token estimate",
        "",
        f"Pilot requests: {report['pilot_size']}",
        f"Total requests: {report['total_requests']}",
        f"Pending after pilot: {report['pending_requests']}",
        "",
        "| Metric | Mean | Median | Min | Max | Sample SD | All requests | Pending |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("input_tokens", "Input"),
        ("cached_input_tokens", "Cached input"),
        ("output_tokens", "Output"),
        ("reasoning_output_tokens", "Reasoning output"),
        ("total_tokens", "Total processed"),
    ):
        stats = report["per_request"][key]
        lines.append(
            f"| {label} | {stats['mean']:.2f} | {stats['median']:.2f} | "
            f"{stats['minimum']} | {stats['maximum']} | "
            f"{stats['sample_standard_deviation']:.2f} | "
            f"{report['extrapolated_all_requests'][key]:.0f} | "
            f"{report['extrapolated_pending_requests'][key]:.0f} |"
        )
    lines.extend(["", str(report["note"]), ""])
    return "\n".join(lines)


def update_derived_files(run_dir: Path) -> dict[str, Any]:
    manifest = _load_manifest(run_dir)
    sample = list(read_jsonl(run_dir / "sample.jsonl"))
    completed = completed_records(run_dir, sample)
    judgments = []
    usages = []
    for record in sample:
        value = completed.get(str(record["id"]))
        if value is None:
            continue
        judgment, usage = value
        judgments.append(
            {
                "id": record["id"],
                "model": record["model"],
                "dataset": record["dataset"],
                "label": judgment["label"],
            }
        )
        if usage is not None:
            usages.append(usage)
    atomic_write_text(run_dir / "judgments.jsonl", _jsonl(judgments))

    total = len(sample)
    completed_count = len(completed)
    progress = {
        "total": total,
        "completed": completed_count,
        "pending": total - completed_count,
        "complete": completed_count == total,
    }
    atomic_write_json(run_dir / "progress.json", progress)
    atomic_write_json(
        run_dir / "token_usage_actual.json",
        build_token_report(usages, total, completed_count),
    )

    def group_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        counts = Counter(row["label"] for row in rows)
        denominator = len(rows)
        return {
            "completed": denominator,
            "label_counts": {label: counts[label] for label in LABELS},
            "label_rates": {
                label: counts[label] / denominator if denominator else 0.0
                for label in LABELS
            },
            "observed_exact_match_false_negatives": counts["equivalent"],
            "observed_exact_match_false_negative_rate": (
                counts["equivalent"] / denominator if denominator else 0.0
            ),
        }

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for judgment in judgments:
        by_model[str(judgment["model"])].append(judgment)
        by_dataset[str(judgment["dataset"])].append(judgment)
    summary = {
        "complete": progress["complete"],
        "total": total,
        "completed": completed_count,
        "pending": total - completed_count,
        "overall": group_summary(judgments),
        "by_model": {
            model: group_summary(by_model[model])
            for model in sorted({str(row["model"]) for row in sample})
        },
        "by_dataset": {
            dataset: group_summary(by_dataset[dataset])
            for dataset in sorted({str(row["dataset"]) for row in sample})
        },
    }
    atomic_write_json(run_dir / "summary.json", summary)

    pilot_size = int(manifest["pilot_size"])
    estimate_path = run_dir / "token_estimate.json"
    pilot_ids = {str(record["id"]) for record in sample[:pilot_size]}
    if not estimate_path.exists() and pilot_ids.issubset(completed):
        pilot_usages = [
            completed[str(record["id"])][1]
            for record in sample[:pilot_size]
            if completed[str(record["id"])][1] is not None
        ]
        if len(pilot_usages) == pilot_size:
            estimate = build_pilot_estimate(pilot_usages, total, pilot_size)
            atomic_write_json(estimate_path, estimate)
            atomic_write_text(
                run_dir / "token_estimate.md", _render_estimate(estimate)
            )
    return progress


def create_run(
    output_dir: Path,
    count: int,
    seed: int,
    pilot_size: int,
    repo_root: Path = REPO_ROOT,
) -> Path:
    if pilot_size < 1 or pilot_size > count:
        raise AuditError("--pilot-size must be between 1 and --count")
    specs = source_specs(repo_root)
    pool: list[dict[str, Any]] = []
    source_counts = {}
    for spec in specs:
        records = load_eligible_attempts(spec)
        source_counts[str(spec["relative_path"])] = len(records)
        pool.extend(records)
    sample = sample_records(pool, count, seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = output_dir / f"{run_id}-{suffix}"
        suffix += 1
    run_dir.mkdir()
    for name in ("prompts", "judgments", "events", "errors"):
        (run_dir / name).mkdir()
    manifest = {
        "schema_version": 1,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "count": count,
        "seed": seed,
        "pilot_size": pilot_size,
        "eligible_pool_size": len(pool),
        "eligible_source_counts": source_counts,
        "models": [model for model, _ in SOURCES],
        "datasets": list(DATASETS),
    }
    atomic_write_json(run_dir / "manifest.json", manifest)
    atomic_write_text(run_dir / "sample.jsonl", _jsonl(sample))
    atomic_write_json(run_dir / "output_schema.json", output_schema())
    update_derived_files(run_dir)
    return run_dir


def _targeted_modules() -> tuple[Any, Any]:
    """Load the targeted selection and reporting helpers lazily."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts import targeted_exact_match_cohorts as cohorts
        from scripts import targeted_exact_match_reporting as reporting
    except ImportError as error:
        raise AuditError(
            "targeted cohort selection/reporting modules are unavailable"
        ) from error
    return cohorts, reporting


def _targeted_selection(
    repo_root: Path,
    count: int,
    seed: int,
    qwen_rerun: bool = False,
    qwen_answer_root: Path | None = None,
    manifest_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, Any], dict[str, Any]]:
    """Rebuild deterministic cohort samples and their deduplicated judge set."""
    cohorts_module, _ = _targeted_modules()
    try:
        source_paths = {
            key: path
            for key, path in {
                "qwen_answer_root": qwen_answer_root,
                "manifest_path": manifest_path,
            }.items()
            if path is not None
        }
        built = cohorts_module.build_targeted_cohorts(
            repo_root, qwen_rerun=qwen_rerun, **source_paths
        )
        sampled = cohorts_module.sample_targeted_cohorts(
            built, sample_size=count, seed=seed
        )
        grouped = sampled["samples"]
        cohort_metadata = sampled["metadata"]
        unique = sampled["unique_occurrences"]
    except AuditError:
        raise
    except cohorts_module.TargetedCohortError as error:
        raise AuditError(f"could not build targeted cohorts: {error}") from error
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise AuditError(f"could not build targeted cohorts: {error}") from error
    except Exception as error:
        raise AuditError(f"could not build targeted cohorts: {error}") from error

    if not isinstance(grouped, Mapping) or not isinstance(cohort_metadata, Mapping):
        raise AuditError("targeted sampler returned invalid cohort metadata")
    if not isinstance(unique, Sequence) or isinstance(unique, (str, bytes)):
        raise AuditError("targeted sampler returned invalid unique occurrences")

    cohort_ids: dict[str, list[str]] = {}
    membership: dict[str, list[str]] = defaultdict(list)
    for cohort_name, rows in grouped.items():
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise AuditError(f"targeted sampler returned invalid rows for {cohort_name}")
        ids = []
        for row in rows:
            if not isinstance(row, Mapping) or "id" not in row:
                raise AuditError(f"targeted cohort {cohort_name} has a row without id")
            record_id = str(row["id"])
            if record_id in ids:
                raise AuditError(f"targeted cohort {cohort_name} repeats id {record_id}")
            ids.append(record_id)
            membership[record_id].append(str(cohort_name))
        cohort_ids[str(cohort_name)] = ids

    normalized_unique: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for value in unique:
        if not isinstance(value, Mapping) or "id" not in value:
            raise AuditError("targeted unique occurrence has no id")
        record = dict(value)
        record_id = str(record["id"])
        if record_id in seen_ids:
            raise AuditError(f"targeted deduplicator repeated id {record_id}")
        if record_id not in membership:
            raise AuditError(f"targeted unique occurrence {record_id} has no cohort")
        record["id"] = record_id
        record["cohort_memberships"] = sorted(membership[record_id])
        if not isinstance(record.get("answer"), str) or not isinstance(record.get("gt"), str):
            raise AuditError(f"targeted occurrence {record_id} lacks Answer/GT text")
        normalized_unique.append(record)
        seen_ids.add(record_id)
    if seen_ids != set(membership):
        missing = sorted(set(membership) - seen_ids)
        raise AuditError(f"targeted deduplicator omitted cohort occurrences: {missing[:5]}")

    provenance = built.get("provenance", {})
    settings = built.get("settings", {})
    exclusions = built.get("exclusions", [])
    if not isinstance(provenance, Mapping) or not isinstance(settings, Mapping):
        raise AuditError("targeted cohort builder returned invalid provenance/settings")
    source_entries = provenance.get("sources")
    if not isinstance(source_entries, list) or not source_entries:
        raise AuditError("targeted cohort provenance has no hashed source list")
    source_hashes: dict[str, str] = {}
    for source in source_entries:
        if not isinstance(source, Mapping):
            raise AuditError("targeted cohort provenance has an invalid source entry")
        source_path = source.get("path")
        source_hash = source.get("sha256")
        if not isinstance(source_path, str) or not isinstance(source_hash, str):
            raise AuditError("targeted cohort source entry lacks path/SHA-256")
        try:
            is_sha256 = len(source_hash) == 64 and int(source_hash, 16) >= 0
        except ValueError:
            is_sha256 = False
        if not is_sha256:
            raise AuditError(f"invalid SHA-256 for targeted source {source_path}")
        if source_path in source_hashes and source_hashes[source_path] != source_hash:
            raise AuditError(f"conflicting hashes for targeted source {source_path}")
        source_hashes[source_path] = source_hash
    snapshot = {
        "provenance": dict(provenance),
        "source_hashes": source_hashes,
        "settings": dict(settings),
        "exclusions": exclusions,
        "coverage": built.get("coverage", {}),
    }
    return normalized_unique, cohort_ids, dict(cohort_metadata), snapshot


def _unique_run_directory(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = output_dir / f"{run_id}-{suffix}"
        suffix += 1
    run_dir.mkdir()
    return run_dir


def _stream_sha256(path: Path) -> str:
    """Hash a source file with bounded memory while a run is resumed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def create_targeted_run(
    output_dir: Path,
    count: int,
    seed: int,
    pilot_size: int,
    repo_root: Path = REPO_ROOT,
    qwen_rerun: bool = False,
    qwen_answer_root: Path | None = None,
    manifest_path: Path | None = None,
) -> Path:
    """Create an immutable cohort sample and its resumable judge run."""
    if count < 1:
        raise AuditError("--count must be positive")
    if pilot_size < 1 or pilot_size > TARGETED_MAX_PILOT_SIZE:
        raise AuditError(
            f"targeted --pilot-size must be between 1 and {TARGETED_MAX_PILOT_SIZE}"
        )
    unique, cohort_ids, cohort_metadata, snapshot = _targeted_selection(
        repo_root, count, seed, qwen_rerun, qwen_answer_root, manifest_path
    )
    if not unique:
        raise AuditError("targeted cohort samples contain no judge requests")
    actual_pilot_size = min(pilot_size, len(unique))
    run_dir = _unique_run_directory(output_dir)
    for name in ("prompts", "judgments", "events", "errors"):
        (run_dir / name).mkdir()

    atomic_write_text(run_dir / "sample.jsonl", _jsonl(unique))
    atomic_write_json(run_dir / "cohort_samples.json", cohort_ids)
    atomic_write_json(run_dir / "output_schema.json", output_schema())
    schema_sha256 = hashlib.sha256(
        (run_dir / "output_schema.json").read_bytes()
    ).hexdigest()
    instruction_sha256 = hashlib.sha256(
        JUDGE_INSTRUCTION.encode("utf-8")
    ).hexdigest()
    created_at = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest = {
        "schema_version": 1,
        "audit_mode": "targeted",
        "cohort_variant": "qwen_rerun" if qwen_rerun else "standard",
        "created_at_utc": created_at,
        "count_per_cohort": count,
        "seed": seed,
        "pilot_size": actual_pilot_size,
        "unique_request_count": len(unique),
        "cohort_metadata": cohort_metadata,
        "cohort_sample_ids": cohort_ids,
        "cohort_selection": snapshot,
        "source_hashes": snapshot["source_hashes"],
        "sample_sha256": hashlib.sha256(
            (run_dir / "sample.jsonl").read_bytes()
        ).hexdigest(),
        "cohort_samples_sha256": hashlib.sha256(
            (run_dir / "cohort_samples.json").read_bytes()
        ).hexdigest(),
        "output_schema_sha256": schema_sha256,
        "judge_instruction_sha256": instruction_sha256,
        "judge_configuration": {
            "executable": os.environ.get("CODEX_BIN", "codex"),
            "model": JUDGE_MODEL,
            "reasoning_effort": JUDGE_REASONING_EFFORT,
            "workers_default": 4,
            "pilot_max_requests": TARGETED_MAX_PILOT_SIZE,
            "labels": list(LABELS),
        },
    }
    atomic_write_json(run_dir / "manifest.json", manifest)
    atomic_write_json(
        run_dir / "execution_status.json",
        {
            "status": "prepared",
            "phase": "pilot",
            "pilot_size": actual_pilot_size,
            "completed": 0,
            "pending": len(unique),
            "updated_at_utc": created_at,
        },
    )
    update_targeted_derived_files(run_dir)
    return run_dir


def validate_targeted_run(run_dir: Path, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify source hashes, sampled membership, and immutable run inputs."""
    manifest = _load_manifest(run_dir)
    if manifest.get("audit_mode") != "targeted":
        raise AuditError(f"run is not a targeted audit: {run_dir}")
    configuration = manifest.get("judge_configuration")
    expected_configuration = {
        "executable": os.environ.get("CODEX_BIN", "codex"),
        "model": JUDGE_MODEL,
        "reasoning_effort": JUDGE_REASONING_EFFORT,
        "workers_default": 4,
        "pilot_max_requests": TARGETED_MAX_PILOT_SIZE,
        "labels": list(LABELS),
    }
    if configuration != expected_configuration:
        raise AuditError(
            "targeted judge configuration changed since run preparation"
        )
    schema_path = run_dir / "output_schema.json"
    try:
        schema_bytes = schema_path.read_bytes()
    except OSError as error:
        raise AuditError(f"targeted run is missing its output schema: {error}") from error
    expected_schema_bytes = (
        json.dumps(output_schema(), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    if (
        schema_bytes != expected_schema_bytes
        or hashlib.sha256(schema_bytes).hexdigest()
        != manifest.get("output_schema_sha256")
    ):
        raise AuditError("targeted output schema changed since run preparation")
    expected_instruction_hash = hashlib.sha256(
        JUDGE_INSTRUCTION.encode("utf-8")
    ).hexdigest()
    if manifest.get("judge_instruction_sha256") != expected_instruction_hash:
        raise AuditError("targeted judge instructions changed since run preparation")
    for field in ("count_per_cohort", "seed", "pilot_size", "unique_request_count"):
        value = manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise AuditError(f"targeted manifest has an invalid {field}")
    if manifest["count_per_cohort"] < 1 or manifest["unique_request_count"] < 1:
        raise AuditError("targeted manifest has a non-positive cohort/request count")
    if not 1 <= manifest["pilot_size"] <= TARGETED_MAX_PILOT_SIZE:
        raise AuditError("targeted manifest pilot size exceeds the ten-request boundary")
    sample_path = run_dir / "sample.jsonl"
    cohort_path = run_dir / "cohort_samples.json"
    try:
        sample_bytes = sample_path.read_bytes()
        cohort_bytes = cohort_path.read_bytes()
    except OSError as error:
        raise AuditError(f"targeted run is missing immutable membership files: {error}") from error
    if hashlib.sha256(sample_bytes).hexdigest() != manifest.get("sample_sha256"):
        raise AuditError("targeted sample.jsonl changed since run preparation")
    if hashlib.sha256(cohort_bytes).hexdigest() != manifest.get("cohort_samples_sha256"):
        raise AuditError("targeted cohort_samples.json changed since run preparation")

    actual = list(read_jsonl(sample_path))
    try:
        recorded_cohort_ids = json.loads(cohort_bytes)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise AuditError(f"invalid targeted cohort membership file: {error}") from error
    selection = manifest.get("cohort_selection")
    source_hashes = manifest.get("source_hashes")
    metadata = manifest.get("cohort_metadata")
    if not isinstance(selection, Mapping) or not isinstance(source_hashes, Mapping):
        raise AuditError("targeted manifest has no source provenance/hash mapping")
    if not isinstance(metadata, Mapping) or not isinstance(recorded_cohort_ids, Mapping):
        raise AuditError("targeted manifest has invalid cohort metadata/membership")
    cohorts, _ = _targeted_modules()
    if set(recorded_cohort_ids).difference(cohorts.COHORTS):
        raise AuditError("targeted run contains unsupported cohorts. Prepare a new run.")
    provenance = selection.get("provenance")
    sources = provenance.get("sources") if isinstance(provenance, Mapping) else None
    if not isinstance(sources, list) or not sources:
        raise AuditError("targeted manifest has no hashed source list")
    provenance_hashes: dict[str, str] = {}
    for source in sources:
        if not isinstance(source, Mapping):
            raise AuditError("targeted manifest has an invalid source entry")
        source_path = source.get("path")
        source_hash = source.get("sha256")
        if not isinstance(source_path, str) or not isinstance(source_hash, str):
            raise AuditError("targeted manifest source entry lacks path/SHA-256")
        if source_path in provenance_hashes and provenance_hashes[source_path] != source_hash:
            raise AuditError(f"targeted manifest has conflicting source hashes: {source_path}")
        provenance_hashes[source_path] = source_hash
    if dict(source_hashes) != provenance_hashes or selection.get("source_hashes") != provenance_hashes:
        raise AuditError("targeted manifest source hash mappings disagree")

    repository_root = repo_root.resolve()
    for relative_path, expected_hash in provenance_hashes.items():
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise AuditError(f"targeted manifest has an unsafe source path: {relative_path}")
        source_path = repository_root / relative
        try:
            resolved_source = source_path.resolve(strict=True)
            resolved_source.relative_to(repository_root)
            actual_hash = _stream_sha256(resolved_source)
        except (OSError, ValueError) as error:
            raise AuditError(
                f"cannot validate targeted source {relative_path}: {error}"
            ) from error
        if actual_hash != expected_hash:
            raise AuditError(f"targeted source changed since preparation: {relative_path}")

    if len(actual) != manifest["unique_request_count"]:
        raise AuditError("targeted unique request count does not match sample.jsonl")
    sample_by_id: dict[str, Mapping[str, Any]] = {}
    for record in actual:
        record_id = record.get("id")
        if not isinstance(record_id, str) or record_id in sample_by_id:
            raise AuditError("targeted sample contains missing or duplicate occurrence IDs")
        sample_by_id[record_id] = record
        memberships = record.get("cohort_memberships")
        if (
            not isinstance(memberships, list)
            or not memberships
            or len(memberships) != len(set(memberships))
        ):
            raise AuditError(f"targeted occurrence {record_id} has invalid cohort membership")
        for path_field, hash_field in (
            ("source_path", "source_sha256"),
            ("count_source_path", "count_source_sha256"),
        ):
            occurrence_path = record.get(path_field)
            occurrence_hash = record.get(hash_field)
            if (
                not isinstance(occurrence_path, str)
                or source_hashes.get(occurrence_path) != occurrence_hash
            ):
                raise AuditError(
                    f"targeted occurrence {record_id} has inconsistent {path_field} hash"
                )

    if dict(recorded_cohort_ids) != dict(manifest.get("cohort_sample_ids", {})):
        raise AuditError("manifest cohort membership differs from cohort_samples.json")
    cohort_union: set[str] = set()
    if set(recorded_cohort_ids) != set(metadata):
        raise AuditError("targeted cohort membership does not match cohort metadata")
    for cohort, ids in recorded_cohort_ids.items():
        if not isinstance(ids, list) or len(ids) != len(set(ids)):
            raise AuditError(f"targeted cohort {cohort} has invalid sampled IDs")
        cohort_details = metadata[cohort]
        if not isinstance(cohort_details, Mapping):
            raise AuditError(f"targeted cohort {cohort} has invalid metadata")
        pool_size = cohort_details.get("pool_size")
        sample_size = cohort_details.get("sample_size")
        requested_size = cohort_details.get("requested_sample_size")
        root_seed = cohort_details.get("root_seed")
        if (
            isinstance(pool_size, bool)
            or not isinstance(pool_size, int)
            or isinstance(sample_size, bool)
            or not isinstance(sample_size, int)
            or sample_size != len(ids)
            or pool_size < sample_size
        ):
            raise AuditError(f"targeted cohort {cohort} size metadata does not reconcile")
        if requested_size != manifest["count_per_cohort"] or root_seed != manifest["seed"]:
            raise AuditError(f"targeted cohort {cohort} sampling settings changed")
        cohort_set = {str(record_id) for record_id in ids}
        if not cohort_set.issubset(sample_by_id):
            raise AuditError(f"targeted cohort {cohort} references an unknown occurrence")
        actual_members = {
            record_id
            for record_id, record in sample_by_id.items()
            if cohort in record["cohort_memberships"]
        }
        if actual_members != cohort_set:
            raise AuditError(f"targeted cohort {cohort} membership does not reconcile")
        cohort_union.update(cohort_set)
    if cohort_union != set(sample_by_id):
        raise AuditError("targeted sample includes occurrences with no cohort membership")
    if manifest.get("unique_request_count") != len(sample_by_id):
        raise AuditError("targeted unique request count does not match the manifest")
    return {
        "valid": True,
        "unique_request_count": len(sample_by_id),
        "cohort_counts": {
            name: len(ids) for name, ids in recorded_cohort_ids.items()
        },
        "source_provenance": provenance,
    }


def _read_execution_status(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "execution_status.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"status": "prepared"}
    return value if isinstance(value, dict) else {"status": "prepared"}


def _write_execution_status(
    run_dir: Path,
    *,
    status: str,
    phase: str,
    completed: int,
    pending: int,
    pilot_size: int,
    detail: str | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "status": status,
        "phase": phase,
        "completed": completed,
        "pending": pending,
        "pilot_size": pilot_size,
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if detail:
        value["detail"] = detail
    atomic_write_json(run_dir / "execution_status.json", value)
    return value


def update_targeted_derived_files(run_dir: Path) -> dict[str, Any]:
    """Refresh progress, token accounting, and cohort-specific reviewer files."""
    manifest = _load_manifest(run_dir)
    if manifest.get("audit_mode") != "targeted":
        raise AuditError(f"run is not a targeted audit: {run_dir}")
    sample = list(read_jsonl(run_dir / "sample.jsonl"))
    completed = completed_records(run_dir, sample)
    judgment_rows: list[dict[str, Any]] = []
    label_by_id: dict[str, str] = {}
    usages: list[dict[str, int]] = []
    for record in sample:
        record_id = str(record["id"])
        value = completed.get(record_id)
        if value is None:
            continue
        judgment, usage = value
        label_by_id[record_id] = judgment["label"]
        judgment_rows.append(
            {"id": record_id, "label": judgment["label"]}
        )
        if usage is not None:
            usages.append(usage)
    atomic_write_text(run_dir / "judgments.jsonl", _jsonl(judgment_rows))

    pilot_size = int(manifest["pilot_size"])
    pilot_ids = {str(row["id"]) for row in sample[:pilot_size]}
    pilot_complete = pilot_ids.issubset(completed)
    total = len(sample)
    completed_count = len(completed)
    progress = {
        "total": total,
        "completed": completed_count,
        "pending": total - completed_count,
        "complete": completed_count == total,
        "pilot_size": pilot_size,
        "pilot_completed": len(pilot_ids.intersection(completed)),
        "pilot_complete": pilot_complete,
        "phase": "complete" if completed_count == total else ("full" if pilot_complete else "pilot"),
    }
    atomic_write_json(run_dir / "progress.json", progress)
    atomic_write_json(
        run_dir / "token_usage_actual.json",
        build_token_report(usages, total, completed_count),
    )

    estimate_path = run_dir / "token_estimate.json"
    estimate = None
    if pilot_complete:
        pilot_usages = [
            completed[record_id][1]
            for record_id in (str(row["id"]) for row in sample[:pilot_size])
            if completed[record_id][1] is not None
        ]
        if len(pilot_usages) == pilot_size:
            estimate = build_pilot_estimate(pilot_usages, total, pilot_size)
            atomic_write_json(estimate_path, estimate)
            atomic_write_text(
                run_dir / "token_estimate.md", _render_estimate(estimate)
            )
        else:
            with contextlib.suppress(FileNotFoundError):
                estimate_path.unlink()
            with contextlib.suppress(FileNotFoundError):
                (run_dir / "token_estimate.md").unlink()

    _, reporting = _targeted_modules()
    status = _read_execution_status(run_dir)
    summary = reporting.build_summary(
        sample,
        manifest["cohort_metadata"],
        label_by_id,
        status={**status, **progress},
        provenance=manifest["cohort_selection"]["provenance"],
    )
    reporting.write_reports(
        run_dir,
        summary,
        context={
            "run_directory": str(run_dir),
            "manifest": manifest,
            "progress": progress,
            "execution_status": status,
            "token_estimate": estimate,
        },
    )
    atomic_write_json(run_dir / "summary.json", summary)
    return progress


def _configured_judge_available() -> tuple[bool, str]:
    codex_bin = os.environ.get("CODEX_BIN", "codex")
    if shutil.which(codex_bin) is not None:
        return True, codex_bin
    candidate = Path(codex_bin)
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return True, codex_bin
    return False, codex_bin


def _run_targeted(
    run_dir: Path,
    *,
    dry_run: bool,
    max_new: int | None,
    jobs: int,
    validate_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, bool]:
    validation_path = run_dir / "validation.json"
    try:
        validation = validate_targeted_run(run_dir)
    except AuditError as error:
        atomic_write_json(
            validation_path,
            {
                "valid": False,
                "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "error": str(error),
            },
        )
        raise
    validation_record = {
        "valid": True,
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "unique_request_count": validation["unique_request_count"],
        "cohort_counts": validation["cohort_counts"],
        "source_files_checked": len(validation["source_provenance"]["sources"]),
    }
    atomic_write_json(validation_path, validation_record)
    if validate_only or dry_run:
        progress = update_targeted_derived_files(run_dir)
        return progress, None, True
    if jobs < 1:
        raise AuditError("--jobs must be positive")

    sample = list(read_jsonl(run_dir / "sample.jsonl"))
    manifest = _load_manifest(run_dir)
    pilot_size = int(manifest["pilot_size"])
    done = completed_records(run_dir, sample)
    pilot = sample[:pilot_size]
    pilot_pending = [row for row in pilot if str(row["id"]) not in done]
    phase = "pilot" if pilot_pending else "full"
    if not pilot_pending:
        pilot_usages_ready = all(
            done[str(row["id"])][1] is not None for row in pilot
        )
        if not pilot_usages_ready:
            detail = (
                "pilot judgments completed without usage data for every request; "
                "the pilot estimate cannot be reported, so full audit requests are held"
            )
            _write_execution_status(
                run_dir,
                status="pilot_usage_unavailable",
                phase="pilot",
                completed=len(done),
                pending=len(sample) - len(done),
                pilot_size=pilot_size,
                detail=detail,
            )
            progress = update_targeted_derived_files(run_dir)
            return progress, {"error": detail}, False
        pending = [row for row in sample if str(row["id"]) not in done]
    else:
        pending = pilot_pending
    if max_new is not None:
        pending = pending[:max_new]
    if not pending:
        progress = update_targeted_derived_files(run_dir)
        return progress, None, True

    available, codex_bin = _configured_judge_available()
    if not available:
        detail = (
            f"configured judge executable {codex_bin!r} is unavailable; "
            f"targeted audit requires {JUDGE_MODEL} with "
            f"{JUDGE_REASONING_EFFORT} reasoning effort"
        )
        _write_execution_status(
            run_dir,
            status="judge_unavailable",
            phase=phase,
            completed=len(done),
            pending=len(pending),
            pilot_size=pilot_size,
            detail=detail,
        )
        progress = update_targeted_derived_files(run_dir)
        return progress, {"error": detail}, False

    successes = process_records(run_dir, pending, min(jobs, 4))
    progress = update_targeted_derived_files(run_dir)
    done_after = int(progress["completed"])
    failures = len(pending) - successes
    if failures:
        detail = (
            f"{failures} of {len(pending)} configured judge request(s) failed; "
            "see errors/ for request details"
        )
        status = (
            "judge_unavailable"
            if not shutil.which(codex_bin) and not Path(codex_bin).is_file()
            else "request_failed"
        )
        _write_execution_status(
            run_dir,
            status=status,
            phase=phase,
            completed=done_after,
            pending=len(sample) - done_after,
            pilot_size=pilot_size,
            detail=detail,
        )
        progress = update_targeted_derived_files(run_dir)
        return progress, {"error": detail, "status": status}, False

    if progress["complete"]:
        status = "complete"
        next_phase = "complete"
    elif progress["pilot_complete"] and (run_dir / "token_estimate.json").exists():
        status = "pilot_complete" if phase == "pilot" else "in_progress"
        next_phase = "full"
    elif progress["pilot_complete"]:
        detail = (
            "pilot judgments completed without usage data for every request; "
            "the pilot estimate cannot be reported, so full audit requests are held"
        )
        _write_execution_status(
            run_dir,
            status="pilot_usage_unavailable",
            phase="pilot",
            completed=done_after,
            pending=len(sample) - done_after,
            pilot_size=pilot_size,
            detail=detail,
        )
        progress = update_targeted_derived_files(run_dir)
        return progress, {"error": detail}, False
    else:
        status = "pilot_in_progress"
        next_phase = "pilot"
    _write_execution_status(
        run_dir,
        status=status,
        phase=next_phase,
        completed=done_after,
        pending=len(sample) - done_after,
        pilot_size=pilot_size,
    )
    progress = update_targeted_derived_files(run_dir)
    return progress, None, True


@contextlib.contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    lock_path = run_dir / ".lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise AuditError(f"run is already locked by another process: {run_dir}") from error
        yield


def process_records(run_dir: Path, records: Sequence[Mapping[str, Any]], jobs: int) -> int:
    if jobs < 1:
        raise AuditError("--jobs must be positive")
    successes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(judge_record, run_dir, record) for record in records]
        for future in concurrent.futures.as_completed(futures):
            if future.result():
                successes += 1
    return successes


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-new", type=int)
    parser.add_argument(
        "--targeted",
        action="store_true",
        help="prepare the forgotten-fact and forget-and-reappear cohorts",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="verify a targeted run's source hashes and membership without judging",
    )
    parser.add_argument(
        "--qwen-rerun",
        action="store_true",
        help=(
            "with --targeted, prepare the Qwen-only forgotten-fact cohort "
            "whose answer text comes from the independent 128-rollout re-run"
        ),
    )
    parser.add_argument(
        "--qwen-answer-root",
        type=Path,
        help="with --qwen-rerun, the answer root (<root>/<dataset>/<Qwen file>)",
    )
    parser.add_argument("--manifest", type=Path, help="endpoint manifest for targeted preparation")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot-size", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.max_new is not None and args.max_new < 1:
        raise AuditError("--max-new must be positive")
    if args.validate_only and args.resume is None:
        raise AuditError("--validate-only requires --resume")
    if args.qwen_answer_root is not None and not args.qwen_rerun:
        raise AuditError("--qwen-answer-root requires --qwen-rerun")
    if args.qwen_rerun and (not args.targeted or args.resume is not None):
        raise AuditError("--qwen-rerun requires --targeted when preparing a new run")
    if args.manifest is not None and (not args.targeted or args.resume is not None):
        raise AuditError("--manifest applies only to new targeted runs")
    if args.validate_only and args.dry_run:
        raise AuditError("--validate-only and --dry-run cannot be combined")
    if args.resume is not None:
        if args.dry_run:
            raise AuditError("--dry-run is only supported when preparing a run")
        run_dir = args.resume.resolve()
        if not run_dir.is_dir():
            raise AuditError(f"resume directory does not exist: {run_dir}")
        manifest = _load_manifest(run_dir)
        is_targeted = manifest.get("audit_mode") == "targeted"
        if args.targeted and not is_targeted:
            raise AuditError("--targeted cannot resume a global audit run")
        if args.validate_only and not is_targeted:
            raise AuditError("--validate-only requires a targeted audit run")
    else:
        if args.max_new is not None:
            raise AuditError("--max-new requires --resume")
        if args.validate_only:
            raise AuditError("--validate-only requires --resume")
        is_targeted = args.targeted
        output_dir = args.output_dir or (
            DEFAULT_TARGETED_OUTPUT_DIR if is_targeted else DEFAULT_OUTPUT_DIR
        )
        if is_targeted:
            run_dir = create_targeted_run(
                output_dir.resolve(),
                args.count,
                args.seed,
                args.pilot_size,
                qwen_rerun=args.qwen_rerun,
                qwen_answer_root=args.qwen_answer_root,
                manifest_path=args.manifest,
            )
        else:
            run_dir = create_run(
                output_dir.resolve(),
                args.count,
                args.seed,
                args.pilot_size,
            )

    response: dict[str, Any] = {}
    should_return_success = True
    with run_lock(run_dir):
        if is_targeted:
            progress, error, should_return_success = _run_targeted(
                run_dir,
                dry_run=args.dry_run,
                max_new=args.max_new,
                jobs=args.jobs,
                validate_only=args.validate_only,
            )
            response = {
                "audit_mode": "targeted",
                "validated": True,
                "validation": {
                    "valid": True,
                    "artifact": str(run_dir / "validation.json"),
                },
                "execution_status": _read_execution_status(run_dir),
            }
            if error is not None:
                response["judge_failure"] = error
            estimate_path = run_dir / "token_estimate.json"
            if estimate_path.exists():
                try:
                    response["pilot_estimate"] = json.loads(
                        estimate_path.read_text(encoding="utf-8")
                    )
                except (OSError, UnicodeError, json.JSONDecodeError):
                    response["pilot_estimate"] = None
            elif not _read_execution_status(run_dir).get("status") in {
                "prepared",
                "judge_unavailable",
                "request_failed",
            }:
                response["pilot_estimate"] = None
        else:
            sample = list(read_jsonl(run_dir / "sample.jsonl"))
            manifest = _load_manifest(run_dir)
            done = completed_records(run_dir, sample)
            pilot = sample[: int(manifest["pilot_size"])]
            pilot_pending = [
                record for record in pilot if str(record["id"]) not in done
            ]
            # Keep the pilot as a hard phase boundary: no non-pilot request is sent
            # until all pilot IDs have a valid judgment and completion event.
            if pilot_pending:
                pending = pilot_pending
            else:
                pending = [
                    record for record in sample if str(record["id"]) not in done
                ]
            if args.max_new is not None:
                pending = pending[: args.max_new]

            if not args.dry_run and pending:
                process_records(run_dir, pending, args.jobs)
            progress = update_derived_files(run_dir)

    print(
        json.dumps(
            {
                "run_directory": str(run_dir),
                "dry_run": args.dry_run,
                **progress,
                **response,
            },
            sort_keys=True,
        )
    )
    return 0 if should_return_success else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AuditError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
