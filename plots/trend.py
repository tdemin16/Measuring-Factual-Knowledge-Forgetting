import argparse
import functools
import json
import math
import random
import re
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import fmean, pstdev

import matplotlib
import matplotlib.colors as mcolors
import scienceplots
from matplotlib.lines import Line2D

matplotlib.use("Agg")
from matplotlib import pyplot as plt


TREND_FILENAME = "trend.json"
DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
PLOT_FILENAME = "trend.pdf"
HAMMING_PLOT_FILENAME = "hamming_trend.pdf"
FACT_RECALL_ACCURACY_PLOT_FILENAME = "fact_recall_accuracy_trend.pdf"
FACT_RECALL_CHANGE_RATIO_PLOT_FILENAME = "fact_recall_change_ratio.pdf"
FACT_RECALL_LOG2_FOLD_CHANGE_PLOT_FILENAME = (
    "fact_recall_log2_fold_change.pdf"
)
FACT_RECALL_DELTA_FROM_MIN_PLOT_FILENAME = (
    "fact_recall_accuracy_delta_from_min.pdf"
)
RAW_FACT_RECALL_ACCURACY_PLOT_FILENAME = "fact_recall_accuracy_raw_unfiltered.pdf"
FACT_RECALL_ACCURACY_DISTRIBUTION_PLOT_FILENAME = (
    "fact_recall_accuracy_distribution.pdf"
)
FACT_RECALL_ACCURACY_DISTRIBUTION_ZOOM_PLOT_FILENAME = (
    "fact_recall_accuracy_distribution_0_to_0_1.pdf"
)
MODEL_DATASET_ACCURACY_PLOT_FILENAME = "model_dataset_accuracy_trend.pdf"
FACT_TRAJECTORY_DISTRIBUTION_PLOT_FILENAME = (
    "fact_trajectory_distribution_pie.pdf"
)
BINARY_FACT_RECALL_PLOT_FILENAME = "fact_recall_binary_trend_at_{threshold}.pdf"
PLOT_EXTENSIONS = (".pdf", ".png")
FACT_RECALL_SAMPLE_SIZE = 100
FACT_RECALL_SAMPLE_SEED = 0
BINARY_FACT_RECALL_THRESHOLDS = (1, 2, 8, 16, 32, 64)
BASE_MODEL_RE = re.compile(r"(?:^|[-_/])(?:base|1025)(?:$|[-_/])", re.IGNORECASE)
SFT_MODEL_RE = re.compile(r"(?:^|[-_/])sft(?:$|[-_/])", re.IGNORECASE)
DPO_MODEL_RE = re.compile(r"(?:^|[-_/])dpo(?:$|[-_/])", re.IGNORECASE)
THINK_MODEL_RE = re.compile(r"(?:^|[-_/])think(?:$|[-_/])", re.IGNORECASE)
CHECKPOINT_STEP_RE = re.compile(
    r"(?:^|-)(?:step|checkpoint)-(\d+)$",
    re.IGNORECASE,
)
SMOLLM_CHECKPOINT_PHASES = {
    "lc-4k-to-32k-step-": "4k-32k",
    "lc-32k-to-64k-step-": "32k-64k",
}
COMPACT_CHECKPOINT_ALIASES = {
    "it-mid-training": "mid-tr.",
    "it-soup-APO": "APO",
    "it-LC-expert": "LC-exp.",
    "it-LC_expert": "LC-exp.",
    "SmolLM3-3B": "Final",
    "mid_4_10000": "mid",
    "rl_math": "RL\nmath",
    "rl_code1": "RL\ncode-1",
    "rl_code2": "RL\ncode-2",
    "rl_search": "RL\nsearch",
    "rl_tool-use": "RL\ntool",
    "rl_merged": "RL\nmerge",
    "sft_1_2000": "SFT-1\n2k",
    "sft_1_4000": "SFT-1\n4k",
    "sft_1_6000": "SFT-1\n6k",
    "sft_1_8000": "SFT-1\n8k",
    "sft_1_10000": "SFT-1\n10k",
    "sft_2_1000": "SFT-2\n1k",
    "sft_2_2000": "SFT-2\n2k",
    "sft_2_2500": "SFT-2\n2.5k",
    "main": "final",
}
DATASET_ALIASES = {
    "entity_questions": "EntityQuestions",
    "simpleqa_verified": "SimpleQA Verified",
    "ikp": "Incompressible Knowledge Probes",
}
DATASET_LATEX_ALIASES = {
    "entity_questions": "EO",
    "simpleqa_verified": "SQA",
    "ikp": "IKP",
}
FACT_RECALL_EXCLUDED_DATASETS: set[str] = set()
TRAJECTORY_LABELS = (
    "unknown",
    "reacquired more than once",
    "known",
    r"forgotten \& reacquired",
    "unknown then known then unknown",
    "known then unknown",
    "unknown then known",
)
TRAJECTORY_PLOT_ORDER = (2, 5, 6, 4, 3, 1)
MODEL_FAMILY_ALIASES = {
    "results_olmo_checkpoints": "Olmo-3-7B",
    "results_smollm3_checkpoints": "SmolLM3-3B",
    "results_k2_horizon_checkpoints": "K2-Horizon-7B",
    "results_allenai__Olmo-3-1025-7B-dolci_think_subset": "Olmo-3-7B",
    "results_Qwen__Qwen3.5-9B-Base-dolci_think_subset": "Qwen3.5-9B",
}
CHECKPOINT_MODEL_FAMILIES_ORDER = (
    "results_olmo_checkpoints",
    "results_smollm3_checkpoints",
    "results_k2_horizon_checkpoints",
)
CHECKPOINT_MODEL_FAMILIES = frozenset(
    CHECKPOINT_MODEL_FAMILIES_ORDER
)
DATASET_LINESTYLES = ("-", "--", "-.", ":")
PLOT_CHOICES = (
    "normalized-heatmap",
    "change-ratio",
    "log2-fold-change",
    "delta-from-min",
    "raw-unfiltered",
    "distribution",
    "distribution-zoom",
    "binary",
    "aggregate",
    "trajectory",
)
AFTER_DOLCI_MODEL_FAMILIES = frozenset(
    {
        "results_allenai__Olmo-3-1025-7B-dolci_think_subset",
        "results_Qwen__Qwen3.5-9B-Base-dolci_think_subset",
    }
)


def _isolated_matplotlib_state(function):
    """Restore matplotlib rcParams after a plot is built.

    SciencePlots styles intentionally enable TeX rendering, but ``rcParams``
    are process-global. Keeping a plot's style local prevents one plotting
    entrypoint (or a test that captures its figure before saving) from
    changing the rendering requirements of later plots.
    """

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        with matplotlib.rc_context():
            return function(*args, **kwargs)

    return wrapped


def load_trend(path):
    with path.open("r", encoding="utf-8") as fp:
        trend = json.load(fp)
    return trend


def percent(value):
    return 100.0 * value


def latex_escape(value):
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
    return "".join(replacements.get(char, char) for char in str(value))


def trend_files(root):
    if root.is_file():
        if root.name != TREND_FILENAME:
            raise ValueError(f"Expected a {TREND_FILENAME} file, got {root}")
        return [root]

    paths = (root, *(path for path in root.rglob("*") if path.is_dir()))
    return [
        directory / TREND_FILENAME
        for directory in sorted(paths)
        if (directory / TREND_FILENAME).is_file()
    ]


def trend_file(path):
    if path.is_file():
        if path.name != TREND_FILENAME:
            raise ValueError(f"Expected a {TREND_FILENAME} file, got {path}")
        return path

    candidate = path / TREND_FILENAME
    if not candidate.is_file():
        raise FileNotFoundError(f"No {TREND_FILENAME} found at {candidate}")
    return candidate


def checkpoint_tick_labels(trend):
    labels = trend["checkpoint_labels"]
    return [pretty_checkpoint_label(label) for label in labels]


def compact_checkpoint_tick_labels(trend):
    """Return checkpoint labels short enough for dense heatmap x-axes."""
    labels = []
    for label in trend["checkpoint_labels"]:
        label = str(label)
        step_match = CHECKPOINT_STEP_RE.search(label)
        checkpoint_phase = next(
            (
                phase
                for prefix, phase in SMOLLM_CHECKPOINT_PHASES.items()
                if label.startswith(prefix)
            ),
            None,
        )
        if checkpoint_phase is not None and step_match is not None:
            labels.append(f"{checkpoint_phase}\n{step_match.group(1)}")
        elif step_match is not None:
            labels.append(step_match.group(1))
        else:
            labels.append(
                COMPACT_CHECKPOINT_ALIASES.get(
                    label,
                    pretty_checkpoint_label(label),
                )
            )
    return labels


def pretty_checkpoint_label(label):
    if DPO_MODEL_RE.search(label) is not None:
        return "DPO"
    if BASE_MODEL_RE.search(label) is not None:
        return "base"
    if SFT_MODEL_RE.search(label) is not None:
        return "SFT"
    if THINK_MODEL_RE.search(label) is not None:
        return "Think"
    return label


def transition_tick_labels(trend):
    labels = checkpoint_tick_labels(trend)
    return [f"{start}$\\rightarrow${end}" for start, end in zip(labels, labels[1:])]


def save_plot(fig, output_path):
    for extension in PLOT_EXTENSIONS:
        path = output_path.with_suffix(extension)
        fig.savefig(path, dpi=500)
        print(f"Wrote plot to {path}")


def dataset_slug(trend, trend_path):
    return Path(trend.get("directory", trend_path.parent)).name


def dataset_plot_path(trend, trend_path, filename):
    stem = Path(filename).stem
    return trend_path.parent / f"{stem}_{dataset_slug(trend, trend_path)}"


def model_family_label(path):
    name = path.name
    return MODEL_FAMILY_ALIASES.get(
        name,
        name.removeprefix("results_")
        .removesuffix("_checkpoints")
        .replace("_", " "),
    )


def ordered_checkpoint_families(families):
    """Keep only the checkpoint families in the paper's display order."""
    families_by_name = {family.name: family for family in families}
    return {
        family: families[family]
        for family_name in CHECKPOINT_MODEL_FAMILIES_ORDER
        if (family := families_by_name.get(family_name)) is not None
    }


def sampled_fact_indexes(facts, sample_size=FACT_RECALL_SAMPLE_SIZE):
    eligible_indexes = [
        index
        for index, accuracies in enumerate(facts)
        if not all(accuracy == 0.0 for accuracy in accuracies)
        and not all(accuracy == 1.0 for accuracy in accuracies)
    ]
    sample_size = min(sample_size, len(eligible_indexes))
    rng = random.Random(FACT_RECALL_SAMPLE_SEED)
    return sorted(rng.sample(eligible_indexes, sample_size))


def normalize_fact_accuracies(accuracies):
    minimum = min(accuracies)
    maximum = max(accuracies)
    span = maximum - minimum
    if span == 0.0:
        return [0.5] * len(accuracies)
    return [(accuracy - minimum) / span for accuracy in accuracies]


def subtract_minimum_fact_accuracy(accuracies):
    """Express each checkpoint accuracy relative to the fact's minimum."""
    minimum = min(accuracies)
    return [accuracy - minimum for accuracy in accuracies]


def standardize_fact_accuracies(accuracies):
    average = fmean(accuracies)
    standard_deviation = pstdev(accuracies)
    if standard_deviation == 0.0:
        return [0.0] * len(accuracies)
    return [
        (accuracy - average) / standard_deviation
        for accuracy in accuracies
    ]


def consecutive_change_ratios(accuracies):
    """Return symmetric fold-change magnitudes between adjacent checkpoints."""
    ratios = []
    for start, end in zip(accuracies, accuracies[1:]):
        if start == end:
            ratios.append(1.0)
        elif min(start, end) == 0.0:
            ratios.append(math.inf)
        else:
            ratios.append(max(start, end) / min(start, end))
    return ratios


def consecutive_log2_fold_changes(accuracies, samples_per_question):
    """Return signed, Jeffreys-smoothed log2 changes between checkpoints."""
    if samples_per_question <= 0:
        raise ValueError("samples_per_question must be positive")
    smoothed = [
        (samples_per_question * accuracy + 0.5)
        / (samples_per_question + 1.0)
        for accuracy in accuracies
    ]
    return [
        math.log2(end / start)
        for start, end in zip(smoothed, smoothed[1:])
    ]


def trajectory_category(accuracies):
    if not accuracies:
        raise ValueError("Fact trajectories must contain at least one checkpoint")

    states = [int(accuracy > 0) for accuracy in accuracies]
    runs = tuple(state for state, _ in groupby(states))
    fixed_categories = {
        (0,): 0,
        (1,): 2,
        (0, 1, 0): 4,
        (1, 0): 5,
        (0, 1): 6,
    }
    if runs in fixed_categories:
        return fixed_categories[runs]

    acquisitions = sum(
        start == 0 and end == 1 for start, end in zip(runs, runs[1:])
    )
    reacquisitions = acquisitions - int(runs[0] == 0)
    if reacquisitions == 1:
        return 3
    if reacquisitions >= 2:
        return 1

    raise ValueError(f"Unclassified fact trajectory state sequence: {runs}")


def binary_fact_accuracies(accuracies, samples_per_question, threshold):
    accuracy_threshold = threshold / samples_per_question
    return [
        0.0 if accuracy >= accuracy_threshold else 1.0
        for accuracy in accuracies
    ]


def fact_accuracies(trend_path, trend):
    values = trend.get("fact_accuracies")
    if not isinstance(values, dict):
        print(
            f"Skipping {FACT_RECALL_ACCURACY_PLOT_FILENAME} for {trend_path}: "
            "trend file has no fact_accuracies field. Regenerate it with "
            "analysis/trend.py."
        )
        return None

    facts = values.get("facts")
    if not isinstance(facts, list):
        raise TypeError("fact_accuracies.facts must be a list")
    return facts


def trend_standard_deviations(trend_path, trend):
    facts = fact_accuracies(trend_path, trend)
    if facts is None:
        return None
    if not facts:
        raise ValueError(f"fact_accuracies.facts is empty in {trend_path}")

    checkpoint_count = len(trend["checkpoint_labels"])
    for fact_index, accuracies in enumerate(facts):
        if len(accuracies) != checkpoint_count:
            raise ValueError(
                f"fact_accuracies.facts[{fact_index}] has {len(accuracies)} "
                f"checkpoints, expected {checkpoint_count} for {trend_path}"
            )

    avg_values = trend["avg_trend"]["mean"]
    if len(avg_values) != checkpoint_count:
        raise ValueError(
            f"avg_trend.mean has {len(avg_values)} values, expected "
            f"{checkpoint_count} for {trend_path}"
        )
    if not avg_values:
        raise ValueError(f"avg_trend.mean is empty in {trend_path}")

    adjacent_squared_differences = [
        [
            (end - start) ** 2
            for start, end in zip(accuracies, accuracies[1:])
        ]
        for accuracies in facts
    ]
    if any(not differences for differences in adjacent_squared_differences):
        raise ValueError(
            f"At least two checkpoints are required to compute accuracy "
            f"changes for {trend_path}"
        )

    adjacent_rms_difference = percent(
        math.sqrt(
            fmean(
                difference
                for differences in adjacent_squared_differences
                for difference in differences
            )
        )
    )
    root_mean_max_squared_difference = percent(
        math.sqrt(
            fmean(
                max(differences)
                for differences in adjacent_squared_differences
            )
        )
    )

    eligible_facts = [
        accuracies
        for accuracies in facts
        if not all(accuracy == 0.0 for accuracy in accuracies)
        and not all(accuracy == 1.0 for accuracy in accuracies)
    ]
    if not eligible_facts:
        raise ValueError(
            f"No non-constant-zero-or-one fact trajectories in {trend_path}"
        )

    return (
        fmean(
            pstdev(percent(accuracy) for accuracy in accuracies)
            for accuracies in eligible_facts
        ),
        pstdev(percent(value) for value in avg_values),
        adjacent_rms_difference,
        root_mean_max_squared_difference,
    )


def simpleqa_domain_standard_deviation(trend_path, trend):
    data_path = DATA_ROOT / "simpleqa_verified.json"
    samples = load_trend(data_path)
    facts = trend["fact_accuracies"]["facts"]
    if len(samples) != len(facts):
        raise ValueError(
            f"{data_path} has {len(samples)} samples, but {trend_path} has "
            f"{len(facts)} facts"
        )

    grouped = defaultdict(list)
    for sample, accuracies in zip(samples, facts):
        grouped[sample["domain"]].append(accuracies)

    domain_trajectories = [
        [percent(fmean(values)) for values in zip(*domain_facts)]
        for domain_facts in grouped.values()
    ]
    return fmean(pstdev(trajectory) for trajectory in domain_trajectories)


def first_to_last_fact_changes(trend_path, trend):
    facts = fact_accuracies(trend_path, trend)
    if facts is None:
        return None
    if not facts:
        raise ValueError(f"fact_accuracies.facts is empty in {trend_path}")

    checkpoint_count = len(trend["checkpoint_labels"])
    if checkpoint_count < 2:
        raise ValueError(
            f"At least two checkpoints are required to compare first and "
            f"last fact accuracies for {trend_path}"
        )

    improved = 0
    worsened = 0
    for fact_index, accuracies in enumerate(facts):
        if len(accuracies) != checkpoint_count:
            raise ValueError(
                f"fact_accuracies.facts[{fact_index}] has {len(accuracies)} "
                f"checkpoints, expected {checkpoint_count} for {trend_path}"
            )
        improved += accuracies[-1] > accuracies[0]
        worsened += accuracies[-1] < accuracies[0]

    return percent(improved / len(facts)), percent(worsened / len(facts))


def is_fine_tuning_trend(trend_path, trend):
    directory = Path(trend.get("directory", trend_path.parent))
    return directory.parent.name in AFTER_DOLCI_MODEL_FAMILIES


def print_trend_standard_deviations(paths):
    for trend_path in paths:
        trend = load_trend(trend_path)
        values = trend_standard_deviations(
            trend_path,
            trend,
        )
        if values is None:
            continue
        (
            individual_std,
            global_std,
            adjacent_rms_difference,
            root_mean_max_squared_difference,
        ) = values
        print(f"{trend_path}:")
        print(f"  average per-fact trajectory std: {individual_std:.1f}")
        if is_fine_tuning_trend(trend_path, trend):
            improved_percentage, worsened_percentage = (
                first_to_last_fact_changes(trend_path, trend)
            )
            print(
                "  facts improved from first to last checkpoint: "
                f"{improved_percentage:.1f}%"
            )
            print(
                "  facts worsened from first to last checkpoint: "
                f"{worsened_percentage:.1f}%"
            )
        else:
            print(
                "  adjacent RMS accuracy difference: "
                f"{adjacent_rms_difference:.1f}"
            )
            print(
                "  root mean max squared adjacent accuracy difference: "
                f"{root_mean_max_squared_difference:.1f}"
            )
        if dataset_slug(trend, trend_path) == "simpleqa_verified":
            domain_std = simpleqa_domain_standard_deviation(
                trend_path,
                trend,
            )
            print(f"  average per-domain trajectory std: {domain_std:.1f}")
        print(f"  global average trend std: {global_std:.1f}")
        dataset = DATASET_LATEX_ALIASES.get(
            dataset_slug(trend, trend_path),
            dataset_slug(trend, trend_path).replace("_", " "),
        )
        if is_fine_tuning_trend(trend_path, trend):
            print(
                f"{latex_escape(dataset)} & {improved_percentage:.1f} & "
                f"{worsened_percentage:.1f} \\\\"
            )
        else:
            print(
                f"{latex_escape(dataset)} & {adjacent_rms_difference:.1f} & "
                f"{root_mean_max_squared_difference:.1f} \\\\"
            )


def fact_recall_heatmap_data(
    trend_path,
    transform=normalize_fact_accuracies,
    threshold=None,
    include_all_facts=False,
    transform_uses_sample_size=False,
):
    trend = load_trend(trend_path)
    checkpoint_count = len(trend["checkpoint_labels"])

    facts = fact_accuracies(trend_path, trend)
    if facts is None:
        return None

    fact_count = trend["total_facts"]
    if len(facts) != fact_count:
        raise ValueError(
            f"fact_accuracies has {len(facts)} facts, expected {fact_count}"
        )
    for fact_index, accuracies in enumerate(facts):
        if len(accuracies) != checkpoint_count:
            raise ValueError(
                f"fact_accuracies.facts[{fact_index}] has {len(accuracies)} "
                f"checkpoints, expected {checkpoint_count}"
            )

    fact_indexes = (
        list(range(len(facts)))
        if include_all_facts
        else sampled_fact_indexes(facts)
    )
    if threshold is None:
        if transform_uses_sample_size:
            samples_per_question = trend["samples_per_question"]
            matrix = [
                transform(facts[index], samples_per_question)
                for index in fact_indexes
            ]
        else:
            matrix = [transform(facts[index]) for index in fact_indexes]
    else:
        samples_per_question = trend["samples_per_question"]
        if samples_per_question <= 0:
            raise ValueError(
                f"samples_per_question must be positive in {trend_path}"
            )
        matrix = [
            binary_fact_accuracies(
                facts[index],
                samples_per_question,
                threshold,
            )
            for index in fact_indexes
        ]
    return trend, matrix


def fact_recall_accuracy_distribution_data(
    trend_path: Path,
    probability_min: float = 0.0,
    probability_max: float = 1.0,
    bin_count: int = 10,
    include_upper_bound: bool = True,
) -> tuple[dict, list[list[float]]] | None:
    """Bin checkpoint recall probabilities over the requested interval."""
    if not 0.0 <= probability_min < probability_max <= 1.0:
        raise ValueError(
            "probability bounds must satisfy "
            "0 <= probability_min < probability_max <= 1"
        )
    if bin_count <= 0:
        raise ValueError("bin_count must be positive")

    trend = load_trend(trend_path)
    checkpoint_count = len(trend["checkpoint_labels"])

    facts = fact_accuracies(trend_path, trend)
    if facts is None:
        return None

    total_facts = trend["total_facts"]
    if len(facts) != total_facts:
        raise ValueError(
            f"fact_accuracies has {len(facts)} facts, expected {total_facts} "
            f"for {trend_path}"
        )
    if total_facts == 0:
        raise ValueError(f"No facts found in {trend_path}")

    counts = [[0 for _ in range(checkpoint_count)] for _ in range(bin_count)]
    probability_span = probability_max - probability_min
    for fact_index, accuracies in enumerate(facts):
        if not isinstance(accuracies, list):
            raise TypeError(
                f"fact_accuracies.facts[{fact_index}] must be a list in "
                f"{trend_path}"
            )
        if len(accuracies) != checkpoint_count:
            raise ValueError(
                f"fact_accuracies.facts[{fact_index}] has {len(accuracies)} "
                f"checkpoints, expected {checkpoint_count} for {trend_path}"
            )
        for checkpoint_index, accuracy in enumerate(accuracies):
            if not 0.0 <= accuracy <= 1.0:
                raise ValueError(
                    f"fact_accuracies.facts[{fact_index}]"
                    f"[{checkpoint_index}] is {accuracy}, expected a "
                    f"probability in [0, 1] for {trend_path}"
                )
            if accuracy < probability_min or accuracy > probability_max:
                continue
            if accuracy == probability_max and not include_upper_bound:
                continue
            scaled_accuracy = (
                (accuracy - probability_min) * bin_count / probability_span
            )
            nearest_boundary = round(scaled_accuracy)
            if math.isclose(
                scaled_accuracy,
                nearest_boundary,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                scaled_accuracy = nearest_boundary
            bin_index = min(int(scaled_accuracy), bin_count - 1)
            counts[bin_index][checkpoint_index] += 1

    matrix = [
        [count / total_facts for count in row]
        for row in counts
    ]
    return trend, matrix


def fact_recall_accuracy_distribution_bin_labels(
    probability_min: float,
    probability_max: float,
    bin_count: int,
    include_upper_bound: bool,
) -> list[str]:
    """Build left-closed interval labels for a distribution heatmap."""
    bin_width = (probability_max - probability_min) / bin_count
    labels = []
    for index in range(bin_count):
        lower = probability_min + index * bin_width
        upper = probability_min + (index + 1) * bin_width
        closing_bracket = (
            "]" if include_upper_bound and index == bin_count - 1 else ")"
        )
        labels.append(f"[{lower:g}, {upper:g}{closing_bracket}")
    return labels


def fact_recall_accuracy_distribution_color_max(
    family_panels: list,
    color_max: float | None,
) -> float:
    """Return a fixed color maximum or the shared observed maximum."""
    if color_max is not None:
        return color_max
    observed_max = max(
        value
        for _, panels in family_panels
        for _, _, matrix in panels
        for row in matrix
        for value in row
    )
    return observed_max if observed_max > 0.0 else 1.0


def rounded_delta_color_max(maximum):
    """Round an observed accuracy delta up to the next tenth."""
    return min(1.0, math.ceil(maximum * 10 - 1e-10) / 10) if maximum > 0 else 0.1


@_isolated_matplotlib_state
def _plot_fact_recall_accuracy_families(
    families,
    output_path,
    transform,
    cmap,
    colorbar_label,
    center_zero=False,
    threshold=None,
    figure_title=None,
    include_all_facts=False,
    transition_columns=False,
    log_scale=False,
    transform_uses_sample_size=False,
    figure_height_per_family=2.3,
    titles_on_first_row_only=False,
    panel_colorbars=False,
):
    family_panels = []
    for family, paths in families.items():
        panels = []
        for trend_path in paths:
            if trend_path.parent.name in FACT_RECALL_EXCLUDED_DATASETS:
                continue
            data = fact_recall_heatmap_data(
                trend_path,
                transform=transform,
                threshold=threshold,
                include_all_facts=include_all_facts,
                transform_uses_sample_size=transform_uses_sample_size,
            )
            if data is not None:
                panels.append((trend_path, *data))
        if panels:
            family_panels.append((family, panels))

    if not family_panels:
        return

    has_colorbar = not panel_colorbars and colorbar_label is not None and any(
        dataset_slug(trend, trend_path) == "simpleqa_verified"
        for _, panels in family_panels
        for trend_path, trend, _ in panels
    )
    plt.style.use(["science", "nature"])
    dataset_names = {
        dataset_slug(trend, trend_path)
        for _, panels in family_panels
        for trend_path, trend, _ in panels
    }
    dataset_order = {
        "entity_questions": 0,
        "simpleqa_verified": 1,
        "ikp": 2,
    }
    datasets = sorted(
        dataset_names,
        key=lambda dataset: (dataset_order.get(dataset, len(dataset_order)), dataset),
    )
    figure_width = 7.5 if panel_colorbars else 7.0
    figure_height = figure_height_per_family * len(family_panels)
    fig = plt.figure(figsize=(figure_width, figure_height))
    width_ratios = [1.0] * len(datasets)
    if has_colorbar:
        width_ratios.append(0.04)
    grid = fig.add_gridspec(
        len(family_panels),
        len(width_ratios),
        width_ratios=width_ratios,
    )
    if log_scale:
        has_infinite_value = any(
            math.isinf(value)
            for _, panels in family_panels
            for _, _, matrix in panels
            for row in matrix
            for value in row
        )
        finite_values = [
            value
            for _, panels in family_panels
            for _, _, matrix in panels
            for row in matrix
            for value in row
            if math.isfinite(value)
        ]
        finite_maximum = max(max(finite_values, default=1.0), 2.0)
        display_maximum = (
            2.0 * finite_maximum if has_infinite_value else finite_maximum
        )
        norm = mcolors.LogNorm(vmin=1.0, vmax=display_maximum)
        family_panels = [
            (
                family,
                [
                    (
                        trend_path,
                        trend,
                        [
                            [
                                display_maximum if math.isinf(value) else value
                                for value in row
                            ]
                            for row in matrix
                        ],
                    )
                    for trend_path, trend, matrix in panels
                ],
            )
            for family, panels in family_panels
        ]
    elif center_zero:
        max_absolute_value = max(
            abs(value)
            for _, panels in family_panels
            for _, _, matrix in panels
            for row in matrix
            for value in row
        )
        if max_absolute_value == 0.0:
            max_absolute_value = 1.0
        norm = mcolors.TwoSlopeNorm(
            vmin=-max_absolute_value,
            vcenter=0.0,
            vmax=max_absolute_value,
        )
    else:
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    colorbar_image = None
    family_axes = defaultdict(list)
    first_ax = None
    panels_by_family_and_dataset = {
        family: {
            dataset_slug(trend, trend_path): (trend_path, trend, matrix)
            for trend_path, trend, matrix in panels
        }
        for family, panels in family_panels
    }

    for row_index, (family, panels) in enumerate(family_panels):
        family_panels_by_dataset = panels_by_family_and_dataset[family]
        for column_index, dataset in enumerate(datasets):
            panel = family_panels_by_dataset.get(dataset)
            ax = fig.add_subplot(grid[row_index, column_index])
            family_axes[family].append(ax)
            if panel is None:
                ax.axis("off")
                continue

            if first_ax is None:
                first_ax = ax
            trend_path, trend, matrix = panel
            image_norm = (
                mcolors.Normalize(
                    vmin=0.0,
                    vmax=rounded_delta_color_max(
                        max((value for row in matrix for value in row), default=0.0)
                    ),
                )
                if panel_colorbars else norm
            )
            image = ax.imshow(
                matrix,
                cmap=cmap,
                norm=image_norm,
                interpolation="nearest",
                aspect="auto",
            )
            ax.set_ylim(len(matrix) - 0.5, -0.5)
            ax.minorticks_off()
            ax.tick_params(top=False, right=False)
            ax.grid(False)

            dataset = dataset_slug(trend, trend_path)
            dataset_name = DATASET_ALIASES.get(
                dataset, dataset.replace("_", " ")
            )
            if not titles_on_first_row_only or row_index == 0:
                ax.set_title(dataset_name)
            if row_index == len(family_panels) - 1:
                ax.set_xlabel(
                    "transition ending at checkpoint"
                    if transition_columns
                    else "checkpoint"
                )
            tick_labels = (
                compact_checkpoint_tick_labels(trend)[1:]
                if transition_columns
                else compact_checkpoint_tick_labels(trend)
            )
            ax.set_xticks(range(len(tick_labels)))
            ax.set_xticklabels(
                tick_labels,
                rotation=90,
                fontsize=4,
                linespacing=0.75,
            )
            ax.tick_params(axis="x", length=0, pad=1)
            ax.set_yticks([])
            if column_index == 0:
                ax.set_ylabel("fact")
            if dataset == "simpleqa_verified":
                colorbar_image = image
            if panel_colorbars:
                colorbar_ax = ax.inset_axes((1.015, 0.0, 0.035, 1.0))
                colorbar = fig.colorbar(image, cax=colorbar_ax)
                colorbar.set_ticks([0.0, image_norm.vmax])
                colorbar.ax.tick_params(labelsize=5, length=2, pad=1)

    if has_colorbar:
        colorbar_ax = fig.add_subplot(grid[:, -1])
        colorbar = fig.colorbar(colorbar_image, cax=colorbar_ax)
        colorbar.set_label(colorbar_label)
        if log_scale and has_infinite_value:
            colorbar.set_ticks([1.0, finite_maximum, display_maximum])
            colorbar.set_ticklabels(
                ["1", f"{finite_maximum:g}", r"$\infty$"]
            )
        elif not center_zero and not log_scale:
            colorbar.set_ticks([0.0, 0.5, 1.0])
    fig.subplots_adjust(
        left=0.12,
        right=0.97,
        bottom=0.10,
        top=0.90,
        wspace=0.15 if panel_colorbars else 0.08,
        hspace=0.30,
    )
    if figure_title is not None:
        fig.suptitle(figure_title, y=0.98)
    for family, axes in family_axes.items():
        bottom = axes[0].get_position().y0
        top = axes[0].get_position().y1
        fig.text(
            0.07,
            (bottom + top) / 2,
            model_family_label(family),
            ha="center",
            va="center",
            rotation=90,
            fontsize=10,
        )

    save_plot(fig, output_path)
    plt.close(fig)


@_isolated_matplotlib_state
def _plot_fact_recall_accuracy_distribution_families(
    families,
    output_path,
    probability_min,
    probability_max,
    bin_count,
    include_upper_bound,
    color_max,
):
    family_panels = []
    for family, paths in families.items():
        panels = []
        for trend_path in paths:
            if trend_path.parent.name in FACT_RECALL_EXCLUDED_DATASETS:
                continue
            data = fact_recall_accuracy_distribution_data(
                trend_path,
                probability_min=probability_min,
                probability_max=probability_max,
                bin_count=bin_count,
                include_upper_bound=include_upper_bound,
            )
            if data is not None:
                panels.append((trend_path, *data))
        if panels:
            family_panels.append((family, panels))

    if not family_panels:
        return

    plt.style.use(["science", "nature"])
    dataset_names = {
        dataset_slug(trend, trend_path)
        for _, panels in family_panels
        for trend_path, trend, _ in panels
    }
    dataset_order = {
        "entity_questions": 0,
        "simpleqa_verified": 1,
        "ikp": 2,
    }
    datasets = sorted(
        dataset_names,
        key=lambda dataset: (dataset_order.get(dataset, len(dataset_order)), dataset),
    )
    has_colorbar = True
    figure_width = 7.0
    figure_height = 2.2 * len(family_panels)
    fig = plt.figure(figsize=(figure_width, figure_height))
    width_ratios = [1.0] * len(datasets)
    if has_colorbar:
        width_ratios.append(0.04)
    grid = fig.add_gridspec(
        len(family_panels),
        len(width_ratios),
        width_ratios=width_ratios,
    )
    color_max = fact_recall_accuracy_distribution_color_max(
        family_panels,
        color_max,
    )
    norm = mcolors.Normalize(vmin=0.0, vmax=color_max)
    colorbar_image = None
    family_axes = defaultdict(list)
    panels_by_family_and_dataset = {
        family: {
            dataset_slug(trend, trend_path): (trend_path, trend, matrix)
            for trend_path, trend, matrix in panels
        }
        for family, panels in family_panels
    }
    bin_labels = fact_recall_accuracy_distribution_bin_labels(
        probability_min,
        probability_max,
        bin_count,
        include_upper_bound,
    )

    for row_index, (family, panels) in enumerate(family_panels):
        family_panels_by_dataset = panels_by_family_and_dataset[family]
        for column_index, dataset in enumerate(datasets):
            panel = family_panels_by_dataset.get(dataset)
            ax = fig.add_subplot(grid[row_index, column_index])
            family_axes[family].append(ax)
            if panel is None:
                ax.axis("off")
                continue

            trend_path, trend, matrix = panel
            image = ax.imshow(
                matrix,
                cmap="viridis",
                norm=norm,
                interpolation="nearest",
                aspect="auto",
                origin="lower",
            )
            ax.minorticks_off()
            ax.tick_params(top=False, right=False)
            ax.grid(False)

            dataset = dataset_slug(trend, trend_path)
            dataset_name = DATASET_ALIASES.get(
                dataset, dataset.replace("_", " ")
            )
            ax.set_title(dataset_name)
            if row_index == len(family_panels) - 1:
                ax.set_xlabel("checkpoint")
            ax.set_xticks([])
            if column_index == 0:
                ax.set_ylabel("recall probability")
                ax.set_yticks(range(bin_count))
                ax.set_yticklabels(bin_labels, fontsize=6)
            else:
                ax.set_yticks([])
            if colorbar_image is None or dataset == "simpleqa_verified":
                colorbar_image = image

    if has_colorbar:
        colorbar_ax = fig.add_subplot(grid[:, -1])
        colorbar = fig.colorbar(colorbar_image, cax=colorbar_ax)
        colorbar.set_label("proportion of facts")
        colorbar.set_ticks([0.0, color_max / 2, color_max])

    fig.subplots_adjust(
        left=0.18,
        right=0.97,
        bottom=0.10,
        top=0.90,
        wspace=0.08,
        hspace=0.18,
    )
    for family, axes in family_axes.items():
        bottom = axes[0].get_position().y0
        top = axes[0].get_position().y1
        fig.text(
            0.07,
            (bottom + top) / 2,
            model_family_label(family),
            ha="center",
            va="center",
            rotation=90,
            fontsize=10,
        )

    save_plot(fig, output_path)
    plt.close(fig)


def plot_fact_recall_accuracy_distribution_families(
    families: dict[Path, list[Path]],
    output_path: Path,
) -> None:
    """Plot the ten-bin distribution over the complete probability range."""
    _plot_fact_recall_accuracy_distribution_families(
        families,
        output_path,
        probability_min=0.0,
        probability_max=1.0,
        bin_count=10,
        include_upper_bound=True,
        color_max=1.0,
    )


def plot_fact_recall_accuracy_distribution_zoom_families(
    families: dict[Path, list[Path]],
    output_path: Path,
) -> None:
    """Plot ten bins over the lower-tenth recall-probability range."""
    _plot_fact_recall_accuracy_distribution_families(
        families,
        output_path,
        probability_min=0.0,
        probability_max=0.1,
        bin_count=10,
        include_upper_bound=False,
        color_max=None,
    )


def plot_fact_recall_accuracy_families(families, output_path):
    families = ordered_checkpoint_families(families)
    _plot_fact_recall_accuracy_families(
        families,
        output_path,
        transform=normalize_fact_accuracies,
        cmap="plasma",
        colorbar_label="relative accuracy",
        figure_height_per_family=1.4,
        titles_on_first_row_only=True,
    )


def plot_fact_recall_delta_from_min_families(families, output_path):
    """Plot per-fact deltas with an independent scale beside each panel."""
    families = ordered_checkpoint_families(families)
    _plot_fact_recall_accuracy_families(
        families,
        output_path,
        transform=subtract_minimum_fact_accuracy,
        cmap="plasma",
        colorbar_label="accuracy above fact minimum",
        figure_height_per_family=1.4,
        titles_on_first_row_only=True,
        panel_colorbars=True,
    )


def plot_fact_recall_change_ratio_families(families, output_path):
    """Plot symmetric fold-change magnitudes between adjacent checkpoints."""
    _plot_fact_recall_accuracy_families(
        families,
        output_path,
        transform=consecutive_change_ratios,
        cmap="magma",
        colorbar_label="fold-change magnitude",
        transition_columns=True,
        log_scale=True,
    )


def plot_fact_recall_log2_fold_change_families(families, output_path):
    """Plot signed, smoothed log2 fold changes between checkpoints."""
    _plot_fact_recall_accuracy_families(
        families,
        output_path,
        transform=consecutive_log2_fold_changes,
        cmap="coolwarm",
        colorbar_label=r"smoothed log$_2$ fold change",
        center_zero=True,
        transition_columns=True,
        transform_uses_sample_size=True,
    )


def plot_raw_unfiltered_fact_recall_accuracy_families(families, output_path):
    """Plot every fact on a shared, untransformed recall-probability scale."""
    _plot_fact_recall_accuracy_families(
        families,
        output_path,
        transform=lambda accuracies: accuracies,
        cmap="viridis",
        colorbar_label="recall probability",
        include_all_facts=True,
    )


def plot_standardized_fact_recall_accuracy_families(families, output_path):
    _plot_fact_recall_accuracy_families(
        families,
        output_path,
        transform=standardize_fact_accuracies,
        cmap="coolwarm",
        colorbar_label="standardized accuracy",
        center_zero=True,
    )


def binary_fact_recall_plot_path(output_path, threshold):
    accuracy_stem = Path(FACT_RECALL_ACCURACY_PLOT_FILENAME).stem
    dataset_suffix = output_path.name.removeprefix(accuracy_stem)
    binary_stem = Path(
        BINARY_FACT_RECALL_PLOT_FILENAME.format(threshold=threshold)
    ).stem
    return output_path.with_name(f"{binary_stem}{dataset_suffix}")


def plot_binary_fact_recall_accuracy_families(families, output_path):
    for threshold in BINARY_FACT_RECALL_THRESHOLDS:
        _plot_fact_recall_accuracy_families(
            families,
            output_path=binary_fact_recall_plot_path(
                output_path,
                threshold,
            ),
            transform=normalize_fact_accuracies,
            cmap="binary",
            colorbar_label=None,
            threshold=threshold,
            figure_title=f"at least {threshold} correct rollouts",
        )


def relative_checkpoint_progress(checkpoint_count):
    if checkpoint_count == 1:
        return [0.0]
    return [
        100.0 * index / (checkpoint_count - 1)
        for index in range(checkpoint_count)
    ]


@_isolated_matplotlib_state
def plot_model_dataset_accuracy_trend(
    families,
    output_path,
    model_families=CHECKPOINT_MODEL_FAMILIES,
):
    series = []
    for family, paths in families.items():
        if family.name not in model_families:
            continue

        for trend_path in paths:
            if trend_path.parent.name in FACT_RECALL_EXCLUDED_DATASETS:
                continue

            trend = load_trend(trend_path)
            labels = trend["checkpoint_labels"]
            accuracies = trend["avg_trend"]["mean"]
            if len(accuracies) != len(labels):
                raise ValueError(
                    f"avg_trend.mean has {len(accuracies)} values, expected "
                    f"{len(labels)} for {trend_path}"
                )
            if not labels:
                raise ValueError(f"No checkpoint labels found for {trend_path}")

            dataset = dataset_slug(trend, trend_path)
            series.append((family, dataset, labels, accuracies))

    if not series:
        return

    plt.style.use(["science", "nature", "grid", "bright"])
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    model_family_order = {
        "results_olmo_checkpoints": 0,
        "results_smollm3_checkpoints": 1,
        "results_k2_horizon_checkpoints": 2,
    }
    plotted_families = sorted(
        {family for family, _, _, _ in series},
        key=lambda family: (
            model_family_order.get(family.name, len(model_family_order)),
            family.name,
        ),
    )
    plotted_datasets = sorted({dataset for _, dataset, _, _ in series})
    family_colors = {
        family: color_cycle[index % len(color_cycle)]
        for index, family in enumerate(plotted_families)
    }
    dataset_linestyles = {
        dataset: DATASET_LINESTYLES[index % len(DATASET_LINESTYLES)]
        for index, dataset in enumerate(plotted_datasets)
    }

    fig, ax = plt.subplots(figsize=(3.5, 2))
    for family, dataset, labels, accuracies in series:
        ax.plot(
            relative_checkpoint_progress(len(labels)),
            [percent(accuracy) for accuracy in accuracies],
            color=family_colors[family],
            linestyle=dataset_linestyles[dataset],
            linewidth=1.5,
        )

    model_handles = [
        Line2D(
            [0],
            [0],
            color=family_colors[family],
            linewidth=1.5,
            label=model_family_label(family),
        )
        for family in plotted_families
    ]
    dataset_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle=dataset_linestyles[dataset],
            linewidth=1.5,
            label=DATASET_ALIASES.get(dataset, dataset.replace("_", " ")),
        )
        for dataset in plotted_datasets
    ]
    ax.legend(
        handles=[*model_handles, *dataset_handles],
        title="model / dataset",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
        ncol=2,
    )

    # ax.spines["top"].set_visible(False)
    # ax.spines["right"].set_visible(False)
    ax.minorticks_off()
    ax.tick_params(top=False, right=False)
    ax.set_xlabel(r"checkpoint progress (\%)")
    ax.set_ylabel(r"average accuracy (\%)")
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(bottom=0.0)
    fig.tight_layout()
    save_plot(fig, output_path)
    plt.close(fig)


def trajectory_percentages(trend_path, trend):
    facts = fact_accuracies(trend_path, trend)
    if facts is None:
        return None

    total_facts = trend["total_facts"]
    if len(facts) != total_facts:
        raise ValueError(
            f"fact_accuracies has {len(facts)} facts, expected {total_facts} "
            f"for {trend_path}"
        )
    if total_facts == 0:
        raise ValueError(f"No facts found in {trend_path}")

    checkpoint_count = len(trend["checkpoint_labels"])
    counts = [0] * len(TRAJECTORY_LABELS)
    for fact_index, accuracies in enumerate(facts):
        if not isinstance(accuracies, list):
            raise TypeError(
                f"fact_accuracies.facts[{fact_index}] must be a list in "
                f"{trend_path}"
            )
        if len(accuracies) != checkpoint_count:
            raise ValueError(
                f"fact_accuracies.facts[{fact_index}] has {len(accuracies)} "
                f"checkpoints, expected {checkpoint_count} for {trend_path}"
            )
        counts[trajectory_category(accuracies)] += 1

    known_fact_count = total_facts - counts[0]
    if known_fact_count == 0:
        raise ValueError(f"No non-unknown facts found in {trend_path}")

    return [
        100.0 * count / known_fact_count
        for count in (counts[index] for index in TRAJECTORY_PLOT_ORDER)
    ]


@_isolated_matplotlib_state
def plot_fact_trajectory_distribution(families, output_path):
    series = []
    for family, paths in families.items():
        for trend_path in paths:
            if trend_path.parent.name in FACT_RECALL_EXCLUDED_DATASETS:
                continue

            trend = load_trend(trend_path)
            percentages = trajectory_percentages(trend_path, trend)
            if percentages is None:
                continue

            dataset = dataset_slug(trend, trend_path)
            dataset_name = DATASET_ALIASES.get(
                dataset, dataset.replace("_", " ")
            )
            series.append(
                (
                    f"{model_family_label(family)}\n{dataset_name}",
                    percentages,
                )
            )

    if not series:
        return

    plt.style.use(["science", "nature", "bright"])
    fig, axes = plt.subplots(
        1,
        len(series),
        figsize=(2.4 * len(series), 2.8),
        squeeze=False,
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    trajectory_labels = [
        TRAJECTORY_LABELS[index] for index in TRAJECTORY_PLOT_ORDER
    ]
    colors = [
        colors[index % len(colors)]
        for index in range(len(trajectory_labels))
    ]
    legend_handles = None

    for ax, (title, percentages) in zip(axes.flat, series):
        wedges, _, _ = ax.pie(
            percentages,
            colors=colors,
            startangle=90,
            counterclock=False,
            autopct=lambda value: f"{value:.1f}\\%" if value >= 5.0 else "",
            pctdistance=0.72,
            textprops={"fontsize": 6},
            wedgeprops={"linewidth": 0.4, "edgecolor": "white"},
        )
        if legend_handles is None:
            legend_handles = wedges
        ax.set_title(title, fontsize=10)

    fig.legend(
        legend_handles,
        trajectory_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=6,
        frameon=False,
        fontsize=7,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.78))
    fig.subplots_adjust(wspace=-0.5)
    save_plot(fig, output_path)
    plt.close(fig)


@_isolated_matplotlib_state
def plot_avg_trend(trend_path):
    trend = load_trend(trend_path)

    labels = checkpoint_tick_labels(trend)
    x_values = list(range(len(labels)))

    avg_trend_at_k = trend["avg_trend_at_k"]["accuracy"]
    avg_trend = trend["avg_trend"]

    plt.style.use(["science", "nature", "discrete-rainbow-8", "grid"])
    fig = plt.figure(figsize=(5.6, 2.5))
    ax = plt.gca()

    for index, k in enumerate(sorted(avg_trend_at_k, key=int)):
        accuracies = avg_trend_at_k[k]

        ax.plot(
            x_values,
            accuracies,
            marker="o",
            markersize=2.5,
            linewidth=1,
            label=f"corr@{k}",
        )

    avg_values = avg_trend["mean"]
    ax.plot(
        x_values,
        avg_values,
        marker="s",
        markersize=2.75,
        linewidth=1.5,
        color="black",
        label="avg",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.minorticks_off()
    ax.tick_params(top=False, right=False)

    ax.set_title("Accuracy across steps")
    ax.set_xlabel("step")
    ax.set_ylabel("accuracy")
    ax.set_xticks(x_values)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylim(bottom=0.0)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.09),
        frameon=False,
        ncol=5,
    )
    fig.tight_layout()

    output_path = dataset_plot_path(trend, trend_path, PLOT_FILENAME)
    save_plot(fig, output_path)
    plt.close(fig)


@_isolated_matplotlib_state
def plot_hamming_trend(trend_path):
    trend = load_trend(trend_path)

    labels = transition_tick_labels(trend)
    x_values = list(range(len(labels)))
    normalized_distances = trend["hamming_trend_at_k"]["normalized_distances"]

    plt.style.use(["science", "nature", "discrete-rainbow-8", "grid"])
    fig = plt.figure(figsize=(5.6, 2.5))
    ax = plt.gca()

    for k in sorted(normalized_distances, key=int):
        distances = normalized_distances[k]

        ax.plot(
            x_values,
            distances,
            marker="o",
            markersize=2.5,
            linewidth=1,
            label=f"corr@{k}",
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.minorticks_off()
    ax.tick_params(top=False, right=False)

    ax.set_title("Normalized Hamming distance across steps")
    ax.set_xlabel("transition")
    ax.set_ylabel("normalized distance")
    ax.set_xticks(x_values)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylim(bottom=0.0)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.09),
        frameon=False,
        ncol=4,
    )
    fig.tight_layout()

    output_path = dataset_plot_path(trend, trend_path, HAMMING_PLOT_FILENAME)
    save_plot(fig, output_path)
    plt.close(fig)


def table_row_label(trend, trend_path):
    directory = Path(trend.get("directory", trend_path.parent))
    return directory.parts[-2].replace("_", " ")


def table_directory_label(trend_path):
    trend = load_trend(trend_path)
    directory = Path(trend.get("directory", trend_path.parent))
    return directory.name.replace("_", " ")


def print_directory_heading(label):
    line = "-" * (len(label) + 2)
    print()
    print(line)
    print(f"|{label}|")
    print(line)


def paths_by_experiment(paths):
    grouped = defaultdict(list)
    for path in paths:
        grouped[table_directory_label(path)].append(path)
    return dict(sorted(grouped.items()))


def paths_by_model_family(paths):
    grouped = defaultdict(list)
    for path in paths:
        grouped[path.parent.parent].append(path)
    return {
        family: sorted(family_paths)
        for family, family_paths in sorted(grouped.items())
    }


def suffixed_plot_path(path, suffix):
    return path.with_name(f"{path.name}{suffix}")


def change_table_row(trend_path):
    trend = load_trend(trend_path)
    changes = trend["score_changes_distribution"]

    return (
        f"{table_row_label(trend, trend_path)} & "
        f"{percent(changes['improved_fraction']):.2f} & "
        f"{percent(changes['worsened_fraction']):.2f} & "
        f"{percent(changes['unchanged_fraction']):.2f} & "
        f"{changes['mean_absolute_change']:.2f} \\\\"
    )


def monotonicity_table_row(trend_path):
    trend = load_trend(trend_path)
    monotonicity = trend["fact_monotonicity_distribution"]

    return (
        f"{table_row_label(trend, trend_path)} & "
        f"{percent(monotonicity['monotonic_fraction']):.2f} & "
        f"{percent(monotonicity['monotonicity_score']):.2f} \\\\"
    )


def corr_table_header(trend):
    labels = [
        f"#{label}" if str(label).isdigit() else label
        for label in trend["checkpoint_labels"]
    ]
    return "corr@k & " + " & ".join(latex_escape(label) for label in labels) + " \\\\"


def corr_table_row(k, accuracies):
    values = [f"{percent(accuracy):.2f}" for accuracy in accuracies]
    return f"corr@{latex_escape(k)} & " + " & ".join(values) + " \\\\"


def print_corr_latex_table(trend_path):
    trend = load_trend(trend_path)
    accuracy = trend["avg_trend_at_k"]["accuracy"]
    checkpoint_count = len(trend["checkpoint_labels"])

    print()
    print(f"% dataset: {latex_escape(table_row_label(trend, trend_path))}")
    print(corr_table_header(trend))
    print("\\toprule")
    for k in sorted(accuracy, key=int):
        accuracies = accuracy[k]
        if len(accuracies) != checkpoint_count:
            raise ValueError(
                f"corr@{k} has {len(accuracies)} values, "
                f"expected {checkpoint_count} for {trend_path}"
            )
        print(corr_table_row(k, accuracies))


def print_latex_table(paths):
    print()
    print("dataset & improved (\\%) & worsened (\\%) & unchanged (\\%) & mean abs. change \\\\")
    print("\\toprule")
    for path in paths:
        print(change_table_row(path))

    print()
    print("dataset & monotonic (\\%) & monotonicity score (\\%) \\\\")
    print("\\toprule")
    for path in paths:
        print(monotonicity_table_row(path))

    for path in paths:
        print_corr_latex_table(path)


def main(args):
    requested_plots = getattr(args, "plot", None)
    if isinstance(requested_plots, str):
        requested_plots = [requested_plots]
    selected_plots = set(
        PLOT_CHOICES if requested_plots is None else requested_plots
    )

    if args.all:
        paths = trend_files(args.directory)
        output_directory = (
            args.directory if args.directory.is_dir() else args.directory.parent
        )
        output_path = (
            output_directory / Path(FACT_RECALL_ACCURACY_PLOT_FILENAME).stem
        )
        change_ratio_output_path = (
            output_directory / Path(FACT_RECALL_CHANGE_RATIO_PLOT_FILENAME).stem
        )
        log2_fold_change_output_path = (
            output_directory
            / Path(FACT_RECALL_LOG2_FOLD_CHANGE_PLOT_FILENAME).stem
        )
        delta_from_min_output_path = (
            output_directory
            / Path(FACT_RECALL_DELTA_FROM_MIN_PLOT_FILENAME).stem
        )
        raw_output_path = (
            output_directory / Path(RAW_FACT_RECALL_ACCURACY_PLOT_FILENAME).stem
        )
        distribution_output_path = (
            output_directory
            / Path(FACT_RECALL_ACCURACY_DISTRIBUTION_PLOT_FILENAME).stem
        )
        distribution_zoom_output_path = (
            output_directory
            / Path(FACT_RECALL_ACCURACY_DISTRIBUTION_ZOOM_PLOT_FILENAME).stem
        )
        model_dataset_output_path = (
            output_directory / Path(MODEL_DATASET_ACCURACY_PLOT_FILENAME).stem
        )
        trajectory_distribution_output_path = (
            output_directory
            / Path(FACT_TRAJECTORY_DISTRIBUTION_PLOT_FILENAME).stem
        )
    else:
        paths = (
            sorted(args.directory.glob(f"*/{TREND_FILENAME}"))
            if args.directory.is_dir()
            else []
        )
        if paths:
            output_path = (
                args.directory / Path(FACT_RECALL_ACCURACY_PLOT_FILENAME).stem
            )
            change_ratio_output_path = (
                args.directory / Path(FACT_RECALL_CHANGE_RATIO_PLOT_FILENAME).stem
            )
            log2_fold_change_output_path = (
                args.directory
                / Path(FACT_RECALL_LOG2_FOLD_CHANGE_PLOT_FILENAME).stem
            )
            delta_from_min_output_path = (
                args.directory
                / Path(FACT_RECALL_DELTA_FROM_MIN_PLOT_FILENAME).stem
            )
            raw_output_path = (
                args.directory / Path(RAW_FACT_RECALL_ACCURACY_PLOT_FILENAME).stem
            )
            distribution_output_path = (
                args.directory
                / Path(FACT_RECALL_ACCURACY_DISTRIBUTION_PLOT_FILENAME).stem
            )
            distribution_zoom_output_path = (
                args.directory
                / Path(FACT_RECALL_ACCURACY_DISTRIBUTION_ZOOM_PLOT_FILENAME).stem
            )
            model_dataset_output_path = (
                args.directory
                / Path(MODEL_DATASET_ACCURACY_PLOT_FILENAME).stem
            )
            trajectory_distribution_output_path = (
                args.directory
                / Path(FACT_TRAJECTORY_DISTRIBUTION_PLOT_FILENAME).stem
            )
        else:
            path = trend_file(args.directory)
            paths = [path]
            trend = load_trend(path)
            output_path = dataset_plot_path(
                trend,
                path,
                FACT_RECALL_ACCURACY_PLOT_FILENAME,
            )
            change_ratio_output_path = dataset_plot_path(
                trend,
                path,
                FACT_RECALL_CHANGE_RATIO_PLOT_FILENAME,
            )
            log2_fold_change_output_path = dataset_plot_path(
                trend,
                path,
                FACT_RECALL_LOG2_FOLD_CHANGE_PLOT_FILENAME,
            )
            delta_from_min_output_path = dataset_plot_path(
                trend,
                path,
                FACT_RECALL_DELTA_FROM_MIN_PLOT_FILENAME,
            )
            raw_output_path = dataset_plot_path(
                trend,
                path,
                RAW_FACT_RECALL_ACCURACY_PLOT_FILENAME,
            )
            distribution_output_path = dataset_plot_path(
                trend,
                path,
                FACT_RECALL_ACCURACY_DISTRIBUTION_PLOT_FILENAME,
            )
            distribution_zoom_output_path = dataset_plot_path(
                trend,
                path,
                FACT_RECALL_ACCURACY_DISTRIBUTION_ZOOM_PLOT_FILENAME,
            )
            model_dataset_output_path = dataset_plot_path(
                trend,
                path,
                MODEL_DATASET_ACCURACY_PLOT_FILENAME,
            )
            trajectory_distribution_output_path = dataset_plot_path(
                trend,
                path,
                FACT_TRAJECTORY_DISTRIBUTION_PLOT_FILENAME,
            )

    if not paths:
        raise FileNotFoundError(
            f"No {TREND_FILENAME} files found under {args.directory}"
        )

    print_trend_standard_deviations(paths)

    # for path in paths:
    #     plot_avg_trend(path)
    #     plot_hamming_trend(path)

    families = paths_by_model_family(paths)
    if args.all:
        after_dolci_families = {
            family: family_paths
            for family, family_paths in families.items()
            if family.name in AFTER_DOLCI_MODEL_FAMILIES
        }
        families = {
            family: family_paths
            for family, family_paths in families.items()
            if family.name not in AFTER_DOLCI_MODEL_FAMILIES
        }
    else:
        after_dolci_families = {}

    if "normalized-heatmap" in selected_plots:
        plot_fact_recall_accuracy_families(
            families,
            output_path=output_path,
        )
    if "change-ratio" in selected_plots:
        plot_fact_recall_change_ratio_families(
            families,
            output_path=change_ratio_output_path,
        )
    if "log2-fold-change" in selected_plots:
        plot_fact_recall_log2_fold_change_families(
            families,
            output_path=log2_fold_change_output_path,
        )
    if "delta-from-min" in selected_plots:
        plot_fact_recall_delta_from_min_families(
            families,
            output_path=delta_from_min_output_path,
        )
    if "raw-unfiltered" in selected_plots:
        plot_raw_unfiltered_fact_recall_accuracy_families(
            families,
            output_path=raw_output_path,
        )
    if "distribution" in selected_plots:
        plot_fact_recall_accuracy_distribution_families(
            families,
            output_path=distribution_output_path,
        )
    if "distribution-zoom" in selected_plots:
        plot_fact_recall_accuracy_distribution_zoom_families(
            families,
            output_path=distribution_zoom_output_path,
        )
    if "binary" in selected_plots:
        plot_binary_fact_recall_accuracy_families(
            families,
            output_path=output_path,
        )
    if "aggregate" in selected_plots:
        plot_model_dataset_accuracy_trend(
            families,
            output_path=model_dataset_output_path,
        )
    if "trajectory" in selected_plots:
        plot_fact_trajectory_distribution(
            families,
            output_path=trajectory_distribution_output_path,
        )

    if after_dolci_families:
        after_dolci_output_path = suffixed_plot_path(
            output_path, "_after_dolci"
        )
        after_dolci_change_ratio_output_path = suffixed_plot_path(
            change_ratio_output_path, "_after_dolci"
        )
        after_dolci_log2_fold_change_output_path = suffixed_plot_path(
            log2_fold_change_output_path, "_after_dolci"
        )
        after_dolci_delta_from_min_output_path = suffixed_plot_path(
            delta_from_min_output_path, "_after_dolci"
        )
        after_dolci_distribution_output_path = suffixed_plot_path(
            distribution_output_path, "_after_dolci"
        )
        after_dolci_distribution_zoom_output_path = suffixed_plot_path(
            distribution_zoom_output_path, "_after_dolci"
        )
        after_dolci_trajectory_distribution_output_path = suffixed_plot_path(
            trajectory_distribution_output_path, "_after_dolci"
        )
        if "normalized-heatmap" in selected_plots:
            plot_fact_recall_accuracy_families(
                after_dolci_families,
                output_path=after_dolci_output_path,
            )
        if "change-ratio" in selected_plots:
            plot_fact_recall_change_ratio_families(
                after_dolci_families,
                output_path=after_dolci_change_ratio_output_path,
            )
        if "log2-fold-change" in selected_plots:
            plot_fact_recall_log2_fold_change_families(
                after_dolci_families,
                output_path=after_dolci_log2_fold_change_output_path,
            )
        if "delta-from-min" in selected_plots:
            plot_fact_recall_delta_from_min_families(
                after_dolci_families,
                output_path=after_dolci_delta_from_min_output_path,
            )
        if "binary" in selected_plots:
            plot_binary_fact_recall_accuracy_families(
                after_dolci_families,
                output_path=after_dolci_output_path,
            )
        if "distribution" in selected_plots:
            plot_fact_recall_accuracy_distribution_families(
                after_dolci_families,
                output_path=after_dolci_distribution_output_path,
            )
        if "distribution-zoom" in selected_plots:
            plot_fact_recall_accuracy_distribution_zoom_families(
                after_dolci_families,
                output_path=after_dolci_distribution_zoom_output_path,
            )
        if "aggregate" in selected_plots:
            plot_model_dataset_accuracy_trend(
                after_dolci_families,
                output_path=suffixed_plot_path(
                    model_dataset_output_path,
                    "_after_dolci",
                ),
                model_families=AFTER_DOLCI_MODEL_FAMILIES,
            )
        if "trajectory" in selected_plots:
            plot_fact_trajectory_distribution(
                after_dolci_families,
                output_path=after_dolci_trajectory_distribution_output_path,
            )

    # if args.all:
    #     for experiment, experiment_paths in paths_by_experiment(paths).items():
    #         print_directory_heading(experiment)
    #         print_latex_table(experiment_paths)
    # else:
    #     print_latex_table(paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directory",
        type=Path,
        required=True,
        help=(
            f"Path to a {TREND_FILENAME} file, a dataset directory, or a "
            "model-family directory containing dataset subdirectories. Use "
            "--all to recursively search multiple model families."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            f"Recursively search --directory for {TREND_FILENAME} files, group "
            "them by model family, and save one combined family heatmap in "
            "--directory."
        ),
    )

    parser.add_argument(
        "--plot",
        action="append",
        choices=PLOT_CHOICES,
        help=(
            "Select a plot to generate; repeat for multiple plots. If omitted, "
            "generate all plots."
        ),
    )
    args = parser.parse_args()
    main(args)
