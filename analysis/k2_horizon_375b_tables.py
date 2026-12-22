"""Rebuttal tables for K2-Horizon-375B-A23B checkpoints (vs K2-Horizon-7B).

Computes, per dataset, for the 375B stages (mid -> RL merged -> SFT1 -> final)
and the matching 7B stages on the same facts:

1. Checkpoint fluctuations: adjacent RMS accuracy difference and RMS of the
   per-fact maximum adjacent difference (the ``fact_fluctuations.tex`` metrics,
   same formula as ``plots/trend.py``), plus the stationary-binomial RMS.
2. Forgotten-and-reappeared (f&r) rate against the stationary-binomial null
   (``analysis/binomial_sampling.bootstrap_trend``; Bonferroni within a model).
3. Facts certified to have lost at least 1 bit between the first and the final
   stage at matched rollout budgets
   (``certified_forgetting_all_facts_summary``).

Incomplete 375B result files are judged in memory with the same exact-match
rule as ``judge.py`` (no files are written back). By default (``--answers-375b
cut``) every 375B answer is re-judged after dropping leaked reasoning: the K2
chat template opens ``<ifm|think_faster>`` but the model often closes with
``</ifm|think>``, so the stored answer keeps its reasoning and substring exact
match can hit inside it. Text through the first K2 close marker is removed
(``extract_natural_answer(..., model_type="k2_horizon")``). The 7B answers are
scored after the same cut. Existing exact-match labels marked as corrected
are reused. Every model is restricted to
the longest prefix of facts finished at all four 375B stages, so the tables
switch to the full datasets automatically once the runs complete.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.binomial_sampling import (
    DEFAULT_SEED,
    TrendCounts,
    adjust_bonferroni,
    bootstrap_trend,
    expected_binomial_rms_fluctuation,
)
from analysis.knowledge_recovery_scaling import certified_forgetting_all_facts_summary
from src.judge_utils import K2_LEAKED_REASONING_CUT, greedy_label_is_correct, is_correct_greedy
from src.rollout_utils import extract_natural_answer

DATASETS = {"entity_questions": "EQ", "simpleqa_verified": "SQA-V", "ikp": "IKP"}
ROOT_375B = Path("results/results_k2_horizon_375b_checkpoints")
ROOT_7B = Path("results/results_k2_horizon_checkpoints")
STAGES = ("mid", "rl_merged", "sft_1", "final")
CHECKPOINTS = {
    "375b": ("mid_4_6000", "rl_merged", "sft_1_2400", "main"),
    "7b": ("mid_4_10000", "rl_merged", "sft_1_10000", "main"),
}
LABELS = {
    "375b": "K2-Horizon-375B-A23B",
    "7b": "K2-Horizon-7B (same 4 stages)",
    "7b_all": "K2-Horizon-7B (all 16 ckpts)",
}
DEFAULT_OUTPUT = Path("results/k2_horizon_analysis/k2_horizon_375b_tables_{answers}.json")
DEFAULT_SIMULATIONS = 10_000
DEFAULT_CACHE = Path("results/k2_horizon_analysis/k2_horizon_375b_outcomes")


def cached_outcomes(
    task: tuple[Path, Path, bool]
) -> tuple[np.ndarray, list[str], int]:
    """``load_outcomes`` with an ``.npz`` cache keyed by source size and mtime.

    The cache stores the fact-by-rollout correctness matrix (``outcomes``),
    the finished-prefix length and the question texts, so later analyses
    (e.g. on a laptop) do not need the multi-GB result JSONs.
    """
    path, cache, cut_reasoning = task
    stat = path.stat()
    key = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{cut_reasoning}"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            if str(stored["source_key"]) == key:
                return (
                    stored["outcomes"],
                    [str(q) for q in stored["questions"]],
                    int(stored["finished"]),
                )
    outcomes, questions, finished = load_outcomes(path, cut_reasoning, rejudge_raw=not cut_reasoning)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        outcomes=outcomes,
        questions=np.asarray(questions),
        finished=finished,
        source=str(path),
        source_key=key,
    )
    tmp.replace(cache)
    return outcomes, questions, finished


def strip_k2_leaked_reasoning(answer: str) -> str:
    """Drop text through the first K2 reasoning close marker, if any."""
    return extract_natural_answer(answer, model_type="k2_horizon")


def judge_exact_match(answer: str, sample: dict[str, Any], cut_reasoning: bool) -> bool:
    """``judge.py``'s exact-match rule, optionally on the post-reasoning text."""
    if cut_reasoning:
        answer = strip_k2_leaked_reasoning(answer)
    return greedy_label_is_correct(is_correct_greedy(answer, sample["answer"], sample))


def load_outcomes(
    path: Path, cut_reasoning: bool = False, *, rejudge_raw: bool = False
) -> tuple[np.ndarray, list[str], int]:
    """Return a fact-by-rollout correctness matrix for finished facts.

    By default use stored labels. Set ``rejudge_raw`` to recompute them from
    original text even if a newer judge already removed leaked reasoning.
    With ``cut_reasoning``, score only the final answer. Unjudged (in-progress) files are judged
    here with ``judge.py``'s exact-match rule.
    Returns ``(outcomes, questions, finished_prefix_length)``.
    """
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("rollout_offset", 0) not in (0, None):
        raise ValueError(f"Expected zero rollout offset in {path}")
    rollouts = int(payload["num_rollouts"])
    if "samples" in payload:
        # Current generation already scores final answers. Older files lack
        # this marker and must be rescored from the retained answer text.
        if (
            cut_reasoning
            and payload.get("answer_judging") == K2_LEAKED_REASONING_CUT
            and payload.get("aggregation") == "correct if any sampled answer is greedily matched"
        ):
            cut_reasoning = False
        samples = payload["samples"]
        outcomes = np.zeros((len(samples), rollouts), dtype=bool)
        for row, sample in enumerate(samples):
            attempts = sample["attempts"]
            if len(attempts) != rollouts:
                raise ValueError(f"Sample {row} has {len(attempts)} attempts in {path}")
            for attempt in attempts:
                outcomes[row, attempt["answer_index"]] = (
                    judge_exact_match(attempt["model_answer"], sample, cut_reasoning)
                    if cut_reasoning or rejudge_raw
                    else attempt["result"] == 1
                )
        questions = [sample["question"] for sample in samples]
        return outcomes, questions, len(samples)

    dataset = payload["dataset"]
    completed = payload["completed_prompt_indices"]
    finished = len(completed)
    if completed != list(range(finished)):
        raise ValueError(f"Finished prompts are not a contiguous prefix in {path}")
    outcomes = np.zeros((finished, rollouts), dtype=bool)
    for row in range(finished):
        answers = payload["answers_by_sample"][row]
        if len(answers) != rollouts or any(answer is None for answer in answers):
            raise ValueError(f"Finished prompt {row} has missing rollouts in {path}")
        for column, answer in enumerate(answers):
            outcomes[row, column] = judge_exact_match(
                answer, dataset[row], cut_reasoning
            )
    questions = [sample["question"] for sample in dataset]
    return outcomes, questions, finished


def rms_metrics(counts: np.ndarray, rollouts: int) -> dict[str, float]:
    """Adjacent RMS and RMS-of-max differences (``plots/trend.py`` formulas)."""
    accuracies = counts / rollouts
    squared = np.diff(accuracies, axis=1) ** 2
    return {
        "rms_diff": float(np.sqrt(squared.mean())),
        "rms_max_diff": float(np.sqrt(squared.max(axis=1).mean())),
        "binomial_rms": expected_binomial_rms_fluctuation(counts, rollouts),
    }


def certified_counts(
    first: np.ndarray, final: np.ndarray, budgets: tuple[int, ...]
) -> dict[int, int]:
    """Facts with a certified loss of at least 1 bit, first -> final stage."""
    base_prefix = {budget: first[:, :budget].sum(axis=1) for budget in budgets}
    post_prefix = {budget: final[:, :budget].sum(axis=1) for budget in budgets}
    summary = certified_forgetting_all_facts_summary(
        base_prefix, post_prefix, facts=first.shape[0], budgets=budgets
    )
    counts = {}
    for record in summary["records"]:
        (threshold,) = [t for t in record["thresholds"] if t["bits"] == 1]
        counts[int(record["budget"])] = int(threshold["count"])
    return counts


def compute(
    simulations: int,
    seed: int,
    cache_root: Path = DEFAULT_CACHE,
    workers: int = 1,
    answers_375b: str = "cut",
) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    trends: dict[str, list[TrendCounts]] = {"375b": [], "7b": [], "7b_all": []}
    all_jobs = [
        (dataset, model, checkpoint, root / dataset / f"{checkpoint}.post_trained.json")
        for dataset in DATASETS
        for model, root in (("375b", ROOT_375B), ("7b", ROOT_7B))
        for checkpoint in CHECKPOINTS[model]
    ]
    def cut(model: str) -> bool:
        return model == "7b" or answers_375b == "cut"

    tasks = [
        (
            path,
            cache_root
            / (f"{model}_k2cut" if cut(model) else model)
            / dataset
            / f"{checkpoint}.npz",
            cut(model),
        )
        for dataset, model, checkpoint, path in all_jobs
    ]
    # Fresh process per file bounds peak memory (large JSON parses).
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
        loaded_all = list(pool.map(cached_outcomes, tasks))
    for dataset, dataset_label in DATASETS.items():
        outcomes: dict[str, list[np.ndarray]] = {}
        finished: dict[str, int] = {}
        reference_questions: list[str] | None = None
        selected = [i for i, job in enumerate(all_jobs) if job[0] == dataset]
        jobs = [all_jobs[i][1:] for i in selected]
        loaded = [loaded_all[i] for i in selected]
        for model in CHECKPOINTS:
            outcomes[model] = []
        for (model, checkpoint, path), (matrix, questions, prefix) in zip(jobs, loaded):
            print(f"{path}: {prefix} finished facts", file=sys.stderr)
            if reference_questions is None:
                reference_questions = questions
            elif questions[: len(reference_questions)] != reference_questions[: len(questions)]:
                raise ValueError(f"Fact order differs in {path}")
            outcomes[model].append(matrix)
            finished[f"{model}/{checkpoint}"] = prefix
        common = min(matrix.shape[0] for matrix in outcomes["375b"])
        rollouts = outcomes["375b"][0].shape[1]
        if any(m.shape[1] != rollouts for ms in outcomes.values() for m in ms):
            raise ValueError("Rollout pools differ between models")

        trend_7b_all = json.loads((ROOT_7B / dataset / "trend.json").read_text())
        all_counts = np.rint(
            np.asarray(trend_7b_all["fact_accuracies"]["facts"])[:common] * rollouts
        ).astype(np.int64)

        budgets = tuple(2**i for i in range(int(np.log2(rollouts)) + 1))
        for model in ("375b", "7b"):
            stack = [matrix[:common] for matrix in outcomes[model]]
            counts = np.stack([matrix.sum(axis=1) for matrix in stack], axis=1)
            trends[model].append(
                TrendCounts(Path(f"{model}/{dataset}"), model, dataset, rollouts, counts)
            )
            rows[f"{model}/{dataset}"] = {
                "model": LABELS[model],
                "dataset": dataset_label,
                "facts": common,
                "stage_accuracy": dict(
                    zip(STAGES, (float(m.mean()) for m in stack))
                ),
                "any_correct": dict(
                    zip(STAGES, (float(m.any(axis=1).mean()) for m in stack))
                ),
                **rms_metrics(counts, rollouts),
                "certified_1bit": certified_counts(stack[0], stack[-1], budgets),
            }
        trends["7b_all"].append(
            TrendCounts(Path(f"7b_all/{dataset}"), "7b_all", dataset, rollouts, all_counts)
        )
        rows[f"7b_all/{dataset}"] = {
            "model": LABELS["7b_all"],
            "dataset": dataset_label,
            "facts": common,
            **rms_metrics(all_counts, rollouts),
        }
        rows[f"375b/{dataset}"]["finished_facts"] = finished

    seeds = np.random.SeedSequence(seed).spawn(3 * len(DATASETS))
    seed_iter = iter(seeds)
    for model, model_trends in trends.items():
        fr_results, movement_results = [], []
        for trend in model_trends:
            parametric_seed, conditional_seed = next(seed_iter).spawn(2)
            fr, _, movement = bootstrap_trend(
                trend,
                simulations=simulations,
                rng=np.random.default_rng(parametric_seed),
                conditional_rng=np.random.default_rng(conditional_seed),
            )
            fr_results.append(fr)
            movement_results.append(movement)
        for fr, movement in zip(
            adjust_bonferroni(fr_results), adjust_bonferroni(movement_results)
        ):
            row = rows[f"{model}/{fr.trend.dataset_key}"]
            row["fr_observed"] = fr.observed
            row["fr_null"] = fr.null_mean
            row["fr_p_adj"] = fr.adjusted_p
            row["rms_p_adj"] = movement.adjusted_p
    return {
        "simulations": simulations,
        "seed": seed,
        "bonferroni": "within model, over the 3 datasets",
        "answers_375b": answers_375b,
        "answers_7b": "cut",
        "rows": rows,
    }


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def render(result: dict[str, Any]) -> str:
    rows = result["rows"]
    order = [
        f"{model}/{dataset}"
        for model in ("7b_all", "7b", "375b")
        for dataset in DATASETS
    ]
    lines = ["## Fluctuations (adjacent checkpoints)", ""]
    lines.append("| Model | Dataset | Facts | RMS diff | RMS max diff | Binomial RMS | p_adj |")
    lines.append("|---|---|---|---|---|---|---|")
    for key in order:
        row = rows[key]
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['facts']} | "
            f"{pct(row['rms_diff'])} | {pct(row['rms_max_diff'])} | "
            f"{pct(row['binomial_rms'])} | {row['rms_p_adj']:.4f} |"
        )
    lines += ["", "## Forgotten and reappeared (f&r) vs stationary-binomial null", ""]
    lines.append("| Model | Dataset | Facts | Obs. f&r | Sim. f&r | p_adj |")
    lines.append("|---|---|---|---|---|---|")
    for key in order:
        row = rows[key]
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['facts']} | "
            f"{pct(row['fr_observed'])} | {pct(row['fr_null'])} | "
            f"{row['fr_p_adj']:.4f} |"
        )
    lines += ["", "## Facts certified to have lost >= 1 bit (mid -> final), matched budget k", ""]
    budgets = sorted(
        {b for key in order if "certified_1bit" in rows[key] for b in rows[key]["certified_1bit"]}
    )
    lines.append("| Model | Dataset | " + " | ".join(f"k={b}" for b in budgets) + " |")
    lines.append("|---|---|" + "---|" * len(budgets))
    for model in ("7b", "375b"):
        totals = dict.fromkeys(budgets, 0)
        for dataset in DATASETS:
            row = rows[f"{model}/{dataset}"]
            cells = [str(row["certified_1bit"][b]) for b in budgets]
            for b in budgets:
                totals[b] += row["certified_1bit"][b]
            lines.append(f"| {row['model']} | {row['dataset']} | " + " | ".join(cells) + " |")
        lines.append(
            f"| {LABELS[model]} | **All** | "
            + " | ".join(f"**{totals[b]}**" for b in budgets)
            + " |"
        )
    lines += ["", "## Stage accuracy (mean rollout EM / any-correct)", ""]
    lines.append("| Model | Dataset | " + " | ".join(STAGES) + " |")
    lines.append("|---|---|" + "---|" * len(STAGES))
    for model in ("7b", "375b"):
        for dataset in DATASETS:
            row = rows[f"{model}/{dataset}"]
            cells = [
                f"{pct(row['stage_accuracy'][s])} / {pct(row['any_correct'][s])}"
                for s in STAGES
            ]
            lines.append(f"| {row['model']} | {row['dataset']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_rebuttal(result: dict[str, Any]) -> str:
    """Three side-by-side tables: K2-Horizon-7B vs 375B on the same 4 stages."""
    rows = result["rows"]
    models = (("7b", "7B"), ("375b", "375B"))
    facts = ", ".join(
        f"{rows[f'375b/{d}']['dataset']} {rows[f'375b/{d}']['facts']}" for d in DATASETS
    )
    note = (
        f"Stages: mid -> RL merged -> SFT1 -> final; 128 rollouts per fact; "
        f"facts: {facts}."
    )
    lines = [
        "**Table 1: Checkpoint fluctuations** (RMS of adjacent-stage accuracy "
        "differences / RMS of each fact's largest adjacent difference). "
        "Binomial: RMS expected from sampling alone.",
        "",
        "| Dataset | 7B RMS diff | 7B RMS max diff | 7B binomial | "
        "375B RMS diff | 375B RMS max diff | 375B binomial |",
        "|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        cells = []
        for model, _ in models:
            row = rows[f"{model}/{dataset}"]
            cells += [pct(row["rms_diff"]), pct(row["rms_max_diff"]), pct(row["binomial_rms"])]
        lines.append(f"| {DATASETS[dataset]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "**Table 2: Forgotten-and-reappeared facts** (observed vs stationary-"
        "binomial null; Bonferroni-adjusted p over the three datasets).",
        "",
        "| Dataset | 7B obs. f&r | 7B sim. f&r | 7B p_adj | "
        "375B obs. f&r | 375B sim. f&r | 375B p_adj |",
        "|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        cells = []
        for model, _ in models:
            row = rows[f"{model}/{dataset}"]
            cells += [pct(row["fr_observed"]), pct(row["fr_null"]), f"{row['fr_p_adj']:.3f}"]
        lines.append(f"| {DATASETS[dataset]} | " + " | ".join(cells) + " |")
    budgets = sorted(int(b) for b in rows[f"375b/{next(iter(DATASETS))}"]["certified_1bit"])
    lines += [
        "",
        "**Table 3: Facts certified to have lost at least 1 bit** (mid -> final, "
        "matched rollout budget k, pooled over EQ / SQA-V / IKP).",
        "",
        "| Model | " + " | ".join(f"k={b}" for b in budgets) + " | EQ / SQA-V / IKP at k=" + str(budgets[-1]) + " |",
        "|---|" + "---|" * (len(budgets) + 1),
    ]
    for model, label in models:
        per = [rows[f"{model}/{d}"]["certified_1bit"] for d in DATASETS]
        totals = [sum(int(c[b] if b in c else c[str(b)]) for c in per) for b in budgets]
        last = " / ".join(
            str(c[budgets[-1]] if budgets[-1] in c else c[str(budgets[-1])]) for c in per
        )
        lines.append(f"| K2-Horizon-{label} | " + " | ".join(map(str, totals)) + f" | {last} |")
    lines += ["", note]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--answers-375b",
        choices=("cut", "raw"),
        default="cut",
        help="Judge 375B answers after dropping leaked K2 reasoning (cut) or raw.",
    )
    parser.add_argument(
        "--from-json",
        type=Path,
        help="Render tables from an existing output JSON instead of recomputing.",
    )
    args = parser.parse_args()
    if args.from_json is not None:
        result = json.loads(args.from_json.read_text(encoding="utf-8"))
        args.from_json.with_name(
            args.from_json.stem + "_rebuttal.md"
        ).write_text(render_rebuttal(result) + "\n", encoding="utf-8")
        print(render_rebuttal(result))
        return
    result = compute(
        args.simulations, args.seed, args.cache, args.workers, args.answers_375b
    )
    output = Path(str(args.output).format(answers=args.answers_375b))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    output.with_suffix(".md").write_text(render(result) + "\n", encoding="utf-8")
    output.with_name(output.stem + "_rebuttal.md").write_text(
        render_rebuttal(result) + "\n", encoding="utf-8"
    )
    print(render(result))
    print(f"\nWrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
