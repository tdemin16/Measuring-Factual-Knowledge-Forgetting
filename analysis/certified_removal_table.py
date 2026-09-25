"""Print a LaTeX table of the three most forgotten facts per group."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from analysis.knowledge_recovery_scaling import (
        clopper_pearson_lower_bound,
        clopper_pearson_upper_bound,
        load_prefix_counts,
    )
except ModuleNotFoundError:  # Direct execution: ``python analysis/...py``.
    from knowledge_recovery_scaling import (  # type: ignore[no-redef]
        clopper_pearson_lower_bound,
        clopper_pearson_upper_bound,
        load_prefix_counts,
    )


DEFAULT_ANALYSIS_JSON = Path(
    "results/knowledge_recovery_scaling/knowledge_recovery_scaling.json"
)
SCREEN_BUDGET = 128
BUDGETS = (128, 256, 512, 1024)
TOP_K = 3
DEFAULT_LABEL = "tab:top-three-forgotten-facts"
ENDPOINT_ALPHA = 0.025
THRESHOLDS = (
    ("count_gt_0", 0, ">"),
    ("count_ge_1", 1, ">="),
    ("count_ge_2", 2, ">="),
    ("count_ge_3", 3, ">="),
)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    """Load and minimally validate the group manifest in an analysis JSON."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load analysis JSON {path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("groups"), list):
        raise ValueError(f"Analysis JSON has no groups list: {path}")
    return payload["groups"]


def _resolve_source_path(source: Any, analysis_json: Path) -> Path:
    """Resolve a source path recorded relative to the repository root."""
    if not isinstance(source, str) or not source:
        raise ValueError("Every source path must be a non-empty string")
    path = Path(source)
    if path.is_absolute():
        return path
    candidates = (
        Path.cwd() / path,
        Path(__file__).resolve().parent.parent / path,
        analysis_json.resolve().parent / path,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _load_fact_records(path: Path) -> list[dict[str, str]]:
    """Load the question and accepted answer for every fact in a result file."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load result JSON {path}: {error}") from error
    samples = payload.get("samples") if isinstance(payload, dict) else None
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"Result JSON has no samples list: {path}")

    records: list[dict[str, str]] = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"Sample {index} is not an object in {path}")
        question = sample.get("question")
        answer = sample.get("answer")
        if not isinstance(question, str) or not isinstance(answer, str):
            raise ValueError(
                f"Sample {index} has invalid question or answer in {path}"
            )
        records.append({"question": question, "accepted_answer": answer})
    return records


def _validate_nested_counts(
    counts_by_budget: dict[int, np.ndarray],
    budgets: Iterable[int],
    endpoint: str,
) -> None:
    """Validate that cumulative counts form genuine nested rollout prefixes."""
    previous_budget = 0
    previous: np.ndarray | None = None
    expected_shape: tuple[int, ...] | None = None
    for budget in budgets:
        if budget not in counts_by_budget:
            raise ValueError(f"{endpoint} counts are missing budget {budget}")
        counts = np.asarray(counts_by_budget[budget])
        if counts.ndim != 1:
            raise ValueError(f"{endpoint} counts at budget {budget} are not a vector")
        if expected_shape is None:
            expected_shape = counts.shape
        elif counts.shape != expected_shape:
            raise ValueError(f"{endpoint} counts are not aligned across budgets")
        if not np.issubdtype(counts.dtype, np.integer):
            raise ValueError(f"{endpoint} counts at budget {budget} are not integers")
        if np.any(counts < 0) or np.any(counts > budget):
            raise ValueError(f"{endpoint} counts at budget {budget} are out of range")
        if previous is not None:
            increment = counts - previous
            if np.any(increment < 0) or np.any(increment > budget - previous_budget):
                raise ValueError(
                    f"{endpoint} prefix counts are not nested at budget {budget}"
                )
        previous = counts
        previous_budget = budget


def summarize_group(
    model: str,
    dataset: str,
    base_counts_by_budget: dict[int, np.ndarray],
    post_counts_by_budget: dict[int, np.ndarray],
    budgets: tuple[int, ...] = BUDGETS,
) -> list[dict[str, Any]]:
    """Compute one table row per budget for an aligned boundary pair."""
    if tuple(budgets) != tuple(sorted(set(budgets))) or not budgets:
        raise ValueError("budgets must be non-empty, unique, and increasing")
    if budgets[0] != SCREEN_BUDGET:
        raise ValueError(f"the first budget must be {SCREEN_BUDGET}")
    _validate_nested_counts(base_counts_by_budget, budgets, "base")
    _validate_nested_counts(post_counts_by_budget, budgets, "post-trained")

    base_128 = np.asarray(base_counts_by_budget[SCREEN_BUDGET])
    post_128 = np.asarray(post_counts_by_budget[SCREEN_BUDGET])
    if base_128.shape != post_128.shape:
        raise ValueError("Base and post-trained counts are not aligned")

    screen = (base_128 >= 1) & (post_128 == 0)
    screen_size = int(np.sum(screen))
    screened_base = base_128[screen]
    base_lower = (
        np.asarray(
            clopper_pearson_lower_bound(
                screened_base, SCREEN_BUDGET, alpha=ENDPOINT_ALPHA
            )
        )
        if screen_size
        else np.empty(0, dtype=float)
    )

    rows = []
    for budget in budgets:
        screened_post = np.asarray(post_counts_by_budget[budget])[screen]
        post_upper = (
            np.asarray(
                clopper_pearson_upper_bound(
                    screened_post, budget, alpha=ENDPOINT_ALPHA
                )
            )
            if screen_size
            else np.empty(0, dtype=float)
        )
        certified_bits = (
            np.log2(base_lower / post_upper)
            if screen_size
            else np.empty(0, dtype=float)
        )
        positive = certified_bits[certified_bits > 0.0]
        row: dict[str, Any] = {
            "model": model,
            "dataset": dataset,
            "budget": budget,
            "screen_size": screen_size,
            "base_correct": int(np.sum(screened_base)),
            "base_trials": SCREEN_BUDGET * screen_size,
            "post_correct": int(np.sum(screened_post)),
            "post_trials": budget * screen_size,
            "mean_positive_bits": (
                float(np.mean(positive)) if positive.size else None
            ),
            "median_positive_bits": (
                float(np.median(positive)) if positive.size else None
            ),
        }
        for key, threshold, comparison in THRESHOLDS:
            selected = (
                certified_bits > threshold
                if comparison == ">"
                else certified_bits >= threshold
            )
            row[key] = int(np.sum(selected))
        rows.append(row)
    return rows


def summarize_top_facts(
    model: str,
    dataset: str,
    fact_records: list[dict[str, str]],
    base_counts_by_budget: dict[int, np.ndarray],
    post_counts_by_budget: dict[int, np.ndarray],
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Return the highest-loss facts at the 128-rollout screening budget."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    _validate_nested_counts(base_counts_by_budget, (SCREEN_BUDGET,), "base")
    _validate_nested_counts(post_counts_by_budget, (SCREEN_BUDGET,), "post-trained")
    base = np.asarray(base_counts_by_budget[SCREEN_BUDGET])
    post = np.asarray(post_counts_by_budget[SCREEN_BUDGET])
    if base.shape != post.shape:
        raise ValueError("Base and post-trained counts are not aligned")
    if len(fact_records) != base.size:
        raise ValueError(
            "Fact metadata and correctness counts have different lengths"
        )
    base_correct = base >= 1
    base_lower = np.asarray(
        clopper_pearson_lower_bound(
            base[base_correct], SCREEN_BUDGET, alpha=ENDPOINT_ALPHA
        )
    )
    post_upper = np.asarray(
        clopper_pearson_upper_bound(
            post[base_correct], SCREEN_BUDGET, alpha=ENDPOINT_ALPHA
        )
    )
    certified_bits = np.log2(base_lower / post_upper)
    candidate_indexes = np.flatnonzero(base_correct)
    positive = certified_bits > 0.0
    candidate_indexes = candidate_indexes[positive]
    candidate_bits = certified_bits[positive]
    # Stable sorting keeps source order as the deterministic tie-breaker.
    order = np.argsort(-candidate_bits, kind="stable")[:top_k]
    rows: list[dict[str, Any]] = []
    for rank, candidate_position in enumerate(order, start=1):
        fact_index = int(candidate_indexes[candidate_position])
        record = fact_records[fact_index]
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "rank": rank,
                "question": record["question"],
                "accepted_answer": record["accepted_answer"],
                "delta_bits": float(candidate_bits[candidate_position]),
                "base_correct": int(base[fact_index]),
                "post_correct": int(post[fact_index]),
            }
        )
    return rows


def build_table_rows(
    analysis_json: Path = DEFAULT_ANALYSIS_JSON,
    budgets: tuple[int, ...] = BUDGETS,
) -> list[dict[str, Any]]:
    """Recompute table rows from boundary files named by an analysis manifest."""
    groups = _load_manifest(analysis_json)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise ValueError(f"Group {index} is not an object")
        model = group.get("model")
        dataset = group.get("dataset")
        source_paths = group.get("source_paths")
        if not isinstance(model, str) or not isinstance(dataset, str):
            raise ValueError(f"Group {index} has invalid model or dataset labels")
        if (
            not isinstance(source_paths, list)
            or len(source_paths) != 2
        ):
            raise ValueError(f"Group {index} must name base and post source paths")
        group_key = (model, dataset)
        if group_key in seen:
            raise ValueError(f"Duplicate model/dataset group: {model} / {dataset}")
        seen.add(group_key)

        base_path, post_path = (
            _resolve_source_path(source, analysis_json) for source in source_paths
        )
        base = load_prefix_counts(base_path, budgets=budgets)
        post = load_prefix_counts(post_path, budgets=budgets)
        if base.fact_keys != post.fact_keys:
            raise ValueError(f"Boundary facts are not aligned for {model} / {dataset}")
        fact_records = _load_fact_records(base_path)
        rows.extend(
            summarize_top_facts(
                model,
                dataset,
                fact_records,
                base.counts_by_budget,
                post.counts_by_budget,
            )
        )
    return rows


def format_bits(value: float | None) -> str:
    """Format a bit value with no more than two decimal places."""
    if value is None:
        return "--"
    if not math.isfinite(value):
        raise ValueError("Certified bit summaries must be finite")
    rounded = round(value, 2)
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def escape_latex(value: str) -> str:
    """Escape a plain-text label for use in LaTeX."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in value)


def render_latex_table(
    rows: list[dict[str, Any]],
    caption: str | None = None,
    label: str | None = DEFAULT_LABEL,
) -> str:
    """Render the requested longtable and no non-LaTeX diagnostics."""
    lines = [
        r"\begin{longtable}[H!]{@{}r p{0.34\linewidth} p{0.18\linewidth} r c c@{}}",
    ]
    if caption is not None:
        lines.append(f"  \\caption{{{escape_latex(caption)}}}" + r"\\")
    if label is not None:
        lines.append(f"  \\label{{{escape_latex(label)}}}" + r"\\")
    lines.extend(
        (
            r"  Rank & Question & Accepted answer &",
            r"  $\Delta\widetilde{K}$ & $c_b/128$ & $c_p/128$ \\",
            r"  \toprule",
            r"  \endfirsthead",
            "",
            r"  Rank & Question & Accepted answer &",
            r"  $\Delta\widetilde{K}$ & $c_b/128$ & $c_p/128$ \\",
            r"  \toprule",
            r"  \endhead",
            "",
            r"  \endfoot",
            "",
        )
    )
    previous_group: tuple[str, str] | None = None
    for index, row in enumerate(rows):
        model = str(row["model"])
        dataset = str(row["dataset"])
        group = (model, dataset)
        if group != previous_group:
            if previous_group is not None:
                lines.append("")
            group_label = (
                f"{escape_latex(model)} --- {escape_latex(dataset)}"
            )
            lines.append(
                f"  \\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{{group_label}}}}}"
                + r"\\"
            )
        is_last = index == len(rows) - 1 or (
            str(rows[index + 1]["model"]),
            str(rows[index + 1]["dataset"]),
        ) != group
        row_ending = r"\\[2pt]" if is_last else r"\\"
        lines.extend(
            (
                f"  {row['rank']} & {escape_latex(str(row['question']))} & "
                f"{escape_latex(str(row['accepted_answer']))} &",
                f"  {format_bits(row['delta_bits'])} & "
                f"$" + f"{row['base_correct']}/{SCREEN_BUDGET}$ & "
                f"$" + f"{row['post_correct']}/{SCREEN_BUDGET}$ " + row_ending,
            )
        )
        previous_group = group
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-json",
        type=Path,
        default=DEFAULT_ANALYSIS_JSON,
        help="analysis manifest containing model/dataset boundary source paths",
    )
    parser.add_argument("--caption", help="optional LaTeX table caption")
    parser.add_argument("--label", default=DEFAULT_LABEL, help="optional LaTeX table label")
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="print row and group counts to stderr",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = build_table_rows(args.analysis_json)
    print(render_latex_table(rows, caption=args.caption, label=args.label))
    if args.diagnostics:
        groups = {(row["model"], row["dataset"]) for row in rows}
        print(
            f"Rendered {len(rows)} rows for {len(groups)} groups",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
