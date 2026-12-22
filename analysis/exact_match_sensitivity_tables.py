"""Recompute Figure 6b after excluding facts with an equivalent answer.

Match each audited fact by model, dataset, question and reference answer.
Check the unfiltered counts against the scaling manifest before applying
the exclusions. Ambiguous judgments do not trigger exclusion. Repeat
``--run`` to pool judgments and write results under the last run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.knowledge_recovery_scaling import (
    ALL_FACTS_CERTIFIED_BUDGETS,
    certified_forgetting_all_facts_summary,
    clopper_pearson_lower_bound,
    clopper_pearson_upper_bound,
    load_prefix_counts,
)

MANIFEST = Path("results/knowledge_recovery_scaling/knowledge_recovery_scaling.json")
DATASET_KEYS = {
    "EntityQuestions": "entity_questions",
    "entity_questions": "entity_questions",
    "SimpleQA Verified": "simpleqa_verified",
    "simpleqa_verified": "simpleqa_verified",
    "IKP": "ikp",
    "ikp": "ikp",
}
DATASET_LABELS = {"entity_questions": "EQ", "simpleqa_verified": "SQA-V", "ikp": "IKP"}
DATASET_ORDER = ("entity_questions", "simpleqa_verified", "ikp")
TABLE_BUDGETS = (128, 1024)
AUDITED_MODELS = {"Olmo-3-7B", "SmolLM3-3B"}

FactId = tuple[str, str, str, str]  # model, dataset key, question, answer


def audited_models(runs: list[Path]) -> set[str]:
    """Models with at least one sampled occurrence in any run."""
    models = set()
    for run in runs:
        with (run / "sample.jsonl").open(encoding="utf-8") as stream:
            models.update(json.loads(line)["model"] for line in stream)
    return models


def load_audits(runs: list[Path]) -> dict[str, Any]:
    """Pool equivalent/ambiguous evidence across audit runs."""
    pooled: dict[str, dict[FactId, dict[str, Any]]] = {"equivalent": {}, "ambiguous": {}}
    for run in runs:
        for label, facts in load_audit(run).items():
            for fact, entry in facts.items():
                target = pooled[label].setdefault(
                    fact, {"occurrences": [], "cohorts": set(), "sources": set()}
                )
                target["occurrences"].extend(entry["occurrences"])
                target["cohorts"].update(entry["cohorts"])
                target["sources"].update(entry["sources"])
    return pooled


def load_audit(run: Path) -> dict[str, Any]:
    """Return equivalent and ambiguous fact sets with their occurrence evidence."""
    labels = {}
    with (run / "judgments.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            labels[row["id"]] = row["label"]
    evidence: dict[str, dict[FactId, dict[str, Any]]] = {
        "equivalent": {}, "ambiguous": {}
    }
    sampled = 0
    with (run / "sample.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sampled += 1
            label = labels.get(row["id"])
            if label is None:
                raise ValueError(f"Missing judgment for occurrence {row['id']}")
            if label not in evidence:
                continue
            fact = (row["model"], DATASET_KEYS[row["dataset"]], row["question"], row["gt"])
            entry = evidence[label].setdefault(
                fact, {"occurrences": [], "cohorts": set(), "sources": set()}
            )
            entry["occurrences"].append(row["id"])
            entry["cohorts"].update(row["cohort_memberships"])
            entry["sources"].add(row["source_path"])
    if sampled != len(labels):
        raise ValueError(f"{sampled} sampled occurrences but {len(labels)} judgments")
    return evidence


def _records(fact_keys: tuple[str, ...]) -> list[dict[str, str]]:
    records = []
    for key in fact_keys:
        core = json.loads(key)
        records.append({"question": core["question"], "accepted_answer": core["answer"]})
    return records


def load_groups(manifest: Path = MANIFEST) -> list[dict[str, Any]]:
    """Load aligned base/post prefix counts for every Fig. 6b endpoint group."""
    with manifest.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    groups = []
    for group in payload["groups"]:
        base_path, post_path = (Path(p) for p in group["source_paths"])
        base = load_prefix_counts(base_path, ALL_FACTS_CERTIFIED_BUDGETS)
        post = load_prefix_counts(post_path, ALL_FACTS_CERTIFIED_BUDGETS)
        if base.fact_keys != post.fact_keys:
            raise ValueError(f"Facts not aligned: {base_path} vs {post_path}")
        published = {
            int(r["budget"]): next(t["count"] for t in r["thresholds"] if t["bits"] == 1)
            for r in group["certified_forgetting_all_facts"]["records"]
        }
        groups.append({
            "model": group["model"],
            "model_key": group["model_key"],
            "dataset": group["dataset_key"],
            "records": _records(base.fact_keys),
            "base": base.counts_by_budget,
            "post": post.counts_by_budget,
            "published": published,
            "source_paths": [str(base_path), str(post_path)],
        })
    return groups


def resolve_exclusions(
    groups: list[dict[str, Any]],
    facts: dict[FactId, Any],
    audited: set[str] | frozenset[str] = frozenset(AUDITED_MODELS),
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, Any]]]:
    """Map audited facts to per-group boolean exclusion masks."""
    index = {}
    for group in groups:
        for position, record in enumerate(group["records"]):
            fact = (group["model"], group["dataset"], record["question"], record["accepted_answer"])
            if fact in index:
                raise ValueError(f"Duplicate fact identity in endpoint group: {fact}")
            index[fact] = position
    masks = {
        (g["model"], g["dataset"]): np.zeros(len(g["records"]), dtype=bool) for g in groups
    }
    resolved = []
    for fact, entry in sorted(facts.items()):
        model, dataset, question, answer = fact
        position = index.get(fact)
        status = "excluded"
        if position is None:
            if model in audited:
                raise ValueError(f"Audited fact not found in endpoint sources: {fact}")
            status = "not_in_fig6b_models"
        else:
            masks[(model, dataset)][position] = True
        resolved.append({
            "model": model, "dataset": dataset, "question": question, "answer": answer,
            "status": status, "fact_index": position,
            "occurrences": entry["occurrences"], "cohorts": sorted(entry["cohorts"]),
            "sources": sorted(entry["sources"]),
        })
    return masks, resolved


def certified_counts(group: dict[str, Any], exclude: np.ndarray) -> dict[int, int]:
    keep = ~exclude
    summary = certified_forgetting_all_facts_summary(
        {b: c[keep] for b, c in group["base"].items()},
        {b: c[keep] for b, c in group["post"].items()},
        facts=int(keep.sum()),
    )
    return {
        int(r["budget"]): int(next(t["count"] for t in r["thresholds"] if t["bits"] == 1))
        for r in summary["records"]
    }


def compute(
    runs: Path | list[Path],
    manifest: Path = MANIFEST,
) -> dict[str, Any]:
    runs = [runs] if isinstance(runs, Path) else list(runs)
    evidence = load_audits(runs)
    groups = load_groups(manifest)
    audited = audited_models(runs) & {group["model"] for group in groups}
    masks, exclusions = resolve_exclusions(groups, evidence["equivalent"], audited)
    _, ambiguous = resolve_exclusions(groups, evidence["ambiguous"], audited)

    fig6b = []
    for group in groups:
        key = (group["model"], group["dataset"])
        empty = np.zeros_like(masks[key])
        original = certified_counts(group, empty)
        if original != group["published"]:
            raise ValueError(f"Empty exclusion does not reproduce Fig. 6b for {key}")
        remaining = certified_counts(group, masks[key])
        excluded_certified = {
            b: int(np.sum(masks[key] & _certified_mask(group, b))) for b in original
        }
        for budget in original:
            if original[budget] - remaining[budget] != excluded_certified[budget]:
                raise ValueError(f"Count does not reconcile for {key} at k={budget}")
        fig6b.append({
            "model": group["model"], "dataset": group["dataset"],
            "facts": len(group["records"]), "excluded": int(masks[key].sum()),
            "original": original, "remaining": remaining,
            "audited": group["model"] in audited,
            "source_paths": group["source_paths"],
        })

    return {
        "audit_runs": [str(run) for run in runs],
        "rule": "exclude a fact if any audited occurrence was judged equivalent",
        "exclusions": exclusions,
        "ambiguous_facts": ambiguous,
        "fig6b": fig6b,
    }


def _certified_mask(group: dict[str, Any], budget: int) -> np.ndarray:
    """Per-fact certified (>=1 bit) indicator at one budget, original facts."""
    out = np.zeros(len(group["records"]), dtype=bool)
    base = np.asarray(group["base"][budget])
    post = np.asarray(group["post"][budget])
    hit = base >= 1
    lower = np.asarray(clopper_pearson_lower_bound(base[hit], budget, alpha=0.025))
    upper = np.asarray(clopper_pearson_upper_bound(post[hit], budget, alpha=0.025))
    out[np.flatnonzero(hit)] = np.log2(lower / upper) >= 1.0
    return out


def format_exclusion_table(result: dict[str, Any]) -> str:
    by_group: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for item in result["exclusions"]:
        by_group[(item["model"], item["dataset"])][item["status"]] += 1
        for cohort in item["cohorts"]:
            by_group[(item["model"], item["dataset"])][cohort] += 1
    lines = [
        "| Model | Dataset | Facts excluded | Forgotten-fact cohort | Forget-and-reappear cohort |",
        "|---|---|---|---|---|",
    ]
    for (model, dataset), counts in sorted(by_group.items()):
        total = counts["excluded"] + counts["not_in_fig6b_models"]
        lines.append(
            f"| {model} | {DATASET_LABELS[dataset]} | {total} | {counts['forgotten_facts']} "
            f"| {counts['forget_and_reappear']} |"
        )
    return "\n".join(lines)


def format_fig6b_table(result: dict[str, Any]) -> str:
    header = " | ".join(f"k={b}" for b in TABLE_BUDGETS)
    lines = [
        f"| Model | Facts (excluded) | {header} | EQ / SQA-V / IKP at k=1024 |",
        "|---|---|" + "---|" * (len(TABLE_BUDGETS) + 1),
    ]
    models = list(dict.fromkeys(r["model"] for r in result["fig6b"]))
    for model in models:
        rows = {r["dataset"]: r for r in result["fig6b"] if r["model"] == model}
        facts = sum(r["facts"] for r in rows.values())
        excluded = sum(r["excluded"] for r in rows.values())
        cells = []
        for budget in TABLE_BUDGETS:
            orig = sum(r["original"][budget] for r in rows.values())
            rem = sum(r["remaining"][budget] for r in rows.values())
            cells.append(f"{orig}" if orig == rem else f"{orig} → {rem}")
        split = " / ".join(
            f"{rows[d]['original'][1024]}" if rows[d]['original'][1024] == rows[d]['remaining'][1024]
            else f"{rows[d]['original'][1024]} → {rows[d]['remaining'][1024]}"
            for d in DATASET_ORDER
        )
        label = model if rows[DATASET_ORDER[0]]["audited"] else f"{model} (unaudited)"
        lines.append(f"| {label} | {facts} ({excluded}) | {' | '.join(cells)} | {split} |")
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    result = compute(args.run, args.manifest)
    out_dir = args.run[-1] / "sensitivity"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "exact_match_sensitivity.json").write_text(
        json.dumps(_jsonable(result), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    text = "\n\n".join([
        "## Excluded facts\n\n" + format_exclusion_table(result),
        "## Fig. 6b: facts certified to have lost at least 1 bit (pooled)\n\n"
        + format_fig6b_table(result),
    ])
    (out_dir / "exact_match_sensitivity_tables.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
