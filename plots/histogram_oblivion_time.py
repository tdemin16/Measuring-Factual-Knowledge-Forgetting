import argparse
import json
from itertools import groupby
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import scienceplots
from matplotlib.ticker import PercentFormatter

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from plots.trend import (
    _isolated_matplotlib_state,
    compact_checkpoint_tick_labels,
)

TREND_FILENAME = "trend.json"
PLOT_FILENAME = "histogram_oblivion_time.pdf"
ROLLOUTS_FILENAME = "histogram_correct_rollouts_after_oblivion_time.pdf"
TRAILING_GROUP_FILENAME = "histogram_correct_group_len_after_oblivion_time.pdf"
TRAJECTORY_DISTRIBUTION_FILENAME = "fact_trajectory_distribution.pdf"
TOP_OBLIVION_FACTS_FILENAME = "top_oblivion_facts_heatmap.pdf"
TOP_OBLIVION_FACT_COUNT = 10
PLOT_EXTENSIONS = (".pdf", ".png")
DATASET_ALIASES = {
    "entity_questions": "EntityQuestions",
    "simpleqa_verified": "SimpleQA Verified",
    "ikp": "Incompressible Knowledge Probes",
}
MODEL_FAMILY_ALIASES = {
    "results_olmo_checkpoints": "Olmo-3-7B",
    "results_smollm3_checkpoints": "SmolLM3-3B",
    "results_k2_horizon_checkpoints": "K2-Horizon-7B",
}
HISTOGRAM_MODEL_FAMILIES = (
    "results_olmo_checkpoints",
    "results_smollm3_checkpoints",
    "results_k2_horizon_checkpoints",
)
HISTOGRAM_DATASETS = (
    "entity_questions",
    "simpleqa_verified",
    "ikp",
)
HISTOGRAM_TICKS = {
    "results_olmo_checkpoints": (1, 2, 4, 8, 16, 22),
    "results_smollm3_checkpoints": (1, 2, 4, 6, 8, 13),
    "results_k2_horizon_checkpoints": (1, 2, 4, 6, 8, 12, 14),
}
TRAJECTORY_EXCLUDED_DATASETS: set[str] = set()
TRAJECTORY_LABELS = (
    "known",
    "unknown",
    "unknown\nthen known",
    "known then\nunknown",
    "forgotten \\&\nreacquired",
    "reacquired\nmore than\nonce",
)


def load_trend(path):
    with path.open("r", encoding="utf-8") as fp:
        trend = json.load(fp)
    return trend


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


def output_path_for(trend_path, filename):
    if trend_path.name.endswith("trend.json"):
        base_name = trend_path.name.removesuffix("trend.json")
        plot_name = Path(filename).stem
        dataset_slug = trend_path.parent.name
        output_name = (
            f"{base_name}.{plot_name}_{dataset_slug}.pdf"
            if base_name
            else f"{plot_name}_{dataset_slug}.pdf"
        )
        return trend_path.with_name(output_name)


def combined_output_path(directory, paths, filename):
    if len(paths) == 1:
        return output_path_for(paths[0], filename)

    output_directory = directory if directory.is_dir() else directory.parent
    return output_directory / Path(filename).stem


def save_plot(fig, output_path):
    for extension in PLOT_EXTENSIONS:
        path = output_path.with_suffix(extension)
        fig.savefig(path, dpi=500)
        print(f"Wrote plot to {path}")


def dataset_slug(trend, trend_path):
    return Path(trend.get("directory", trend_path.parent)).name


def model_family_label(path):
    name = path.name
    return MODEL_FAMILY_ALIASES.get(
        name,
        name.removeprefix("results_")
        .removesuffix("_checkpoints")
        .replace("_", " "),
    )


def trajectory_category(accuracies):
    """Return the mutually exclusive category for one fact trajectory."""
    if not accuracies:
        raise ValueError("Fact trajectories must contain at least one checkpoint")

    states = [int(accuracy > 0) for accuracy in accuracies]
    runs = tuple(state for state, _ in groupby(states))

    fixed_categories = {
        (1,): 0,
        (0,): 1,
        (0, 1): 2,
        (1, 0): 3,
    }
    if runs in fixed_categories:
        return fixed_categories[runs]

    acquisitions = sum(
        start == 0 and end == 1 for start, end in zip(runs, runs[1:])
    )
    reacquisitions = acquisitions - int(runs[0] == 0)
    if reacquisitions == 1:
        return 4
    if reacquisitions >= 2:
        return 5

    # For example, 0 -> 1 -> 0 is intentionally left unclassified.
    return None


def trajectory_percentages(trend, trend_path):
    fact_accuracies = trend.get("fact_accuracies")
    if not isinstance(fact_accuracies, dict):
        raise TypeError(
            f"{trend_path} has no fact_accuracies field; regenerate it with "
            "analysis/trend.py"
        )

    facts = fact_accuracies.get("facts")
    if not isinstance(facts, list):
        raise TypeError(f"fact_accuracies.facts must be a list in {trend_path}")

    total_facts = trend.get("total_facts")
    if total_facts != len(facts):
        raise ValueError(
            f"fact_accuracies has {len(facts)} facts, expected {total_facts} "
            f"for {trend_path}"
        )

    checkpoint_count = len(trend.get("checkpoint_labels", []))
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
        category = trajectory_category(accuracies)
        if category is not None:
            counts[category] += 1

    if total_facts == 0:
        return [0.0] * len(counts)
    return [100.0 * count / total_facts for count in counts]


@_isolated_matplotlib_state
def plot_trajectory_distribution(paths, output_path):
    series = []
    for trend_path in paths:
        trend = load_trend(trend_path)
        dataset = dataset_slug(trend, trend_path)
        if dataset in TRAJECTORY_EXCLUDED_DATASETS:
            continue
        dataset_name = DATASET_ALIASES.get(dataset, dataset.replace("_", " "))
        family_name = model_family_label(trend_path.parent.parent)
        series.append(
            (
                f"{family_name} / {dataset_name}",
                trajectory_percentages(trend, trend_path),
            )
        )

    if not series:
        return

    plt.style.use(["science", "nature", "bright"])
    fig, ax = plt.subplots(figsize=(4, 2.5))
    x_values = list(range(len(TRAJECTORY_LABELS)))
    group_width = 0.9
    bar_width = group_width / len(series)
    # cmap_name = "tab20" if len(series) <= 20 else "hsv"
    # cmap = plt.get_cmap(cmap_name)

    for series_index, (label, percentages) in enumerate(series):
        offsets = [
            x - group_width / 2 + bar_width * (series_index + 0.5)
            for x in x_values
        ]
        color_position = series_index / max(1, len(series) - 1)
        bars = ax.bar(
            offsets,
            percentages,
            width=bar_width,
            # color=cmap(color_position),
            label=label,
        )
        ax.bar_label(
            bars,
            labels=[f"{value:.1f}" for value in percentages],
            padding=1,
            # rotation=90,
            fontsize=4,
        )

    max_percentage = max(value for _, values in series for value in values)
    ax.set_xticks(x_values)
    ax.set_xticklabels(TRAJECTORY_LABELS, fontsize=7)
    # ax.set_ylabel("facts (\\%)")
    # ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    # ax.set_ylim(0.0, max(1.0, max_percentage * 1.2))
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.minorticks_off()
    ax.tick_params(
        which="both",
        left=False,
        right=False,
        top=False,
        bottom=False,
        axis="both",
        labelsize=7,
        labelleft=False,
    )
    ax.legend(
        title="model / dataset",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
        ncol=2,
    )
    fig.tight_layout()
    save_plot(fig, output_path)
    plt.close(fig)


@_isolated_matplotlib_state
def plot_histogram(paths, output_path):
    """Plot oblivion-time histograms by model family and dataset."""
    plt.style.use(["science", "nature", "bright"])
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(
        nrows=len(HISTOGRAM_MODEL_FAMILIES),
        ncols=len(HISTOGRAM_DATASETS),
        figsize=(7.5, 3.2),
        squeeze=False,
    )

    trends = {}
    for trend_path in paths:
        family = trend_path.parent.parent.name
        dataset = trend_path.parent.name
        key = (family, dataset)
        if family in HISTOGRAM_MODEL_FAMILIES and dataset in HISTOGRAM_DATASETS:
            if key in trends:
                raise ValueError(
                    f"Multiple {TREND_FILENAME} files found for {family}/{dataset}"
                )
            trends[key] = load_trend(trend_path)

    for row, family in enumerate(HISTOGRAM_MODEL_FAMILIES):
        for column, dataset in enumerate(HISTOGRAM_DATASETS):
            ax = axes[row, column]
            trend = trends.get((family, dataset))
            if trend is None:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                buckets = []
            else:
                buckets = trend["oblivion_time"]["oblivion_times_buckets"][:-1]
                window_sizes = [
                    window_size
                    for window_size in HISTOGRAM_TICKS[family]
                    if window_size <= len(buckets)
                ]
                counts = [
                    sum(buckets[window_size - 1 :]) for window_size in window_sizes
                ]
                x_values = list(range(1, len(window_sizes) + 1))
                bars = ax.bar(
                    x_values,
                    height=counts,
                    color=color_cycle[row % len(color_cycle)],
                )
                ax.bar_label(
                    bars,
                    labels=counts,
                    label_type="edge",
                    color="black",
                    fontsize=4,
                    padding=1,
                )

            if trend is None:
                x_values = []
                window_sizes = []
            ax.set_xticks(x_values)
            ax.set_xticklabels([str(window_size) for window_size in window_sizes])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.set_yticks([])
            ax.tick_params(
                axis="x",
                which="both",
                bottom=False,
                top=False,
                labelsize=6,
            )

            if row == 0:
                dataset_name = DATASET_ALIASES.get(
                    dataset, dataset.replace("_", " ")
                )
                ax.set_title(dataset_name)
            if column == 0:
                ax.set_ylabel(MODEL_FAMILY_ALIASES[family], fontsize=7)
            if row == len(HISTOGRAM_MODEL_FAMILIES) - 1:
                ax.set_xlabel("Oblivion time", fontsize=7)

    fig.tight_layout()
    save_plot(fig, output_path)
    plt.close(fig)


def top_oblivion_timelines(trend, trend_path):
    """Return the longest recalled-forgotten-recalled fact timelines."""
    checkpoint_count = len(trend.get("checkpoint_labels", []))
    if checkpoint_count == 0:
        raise ValueError(f"No checkpoint labels found in {trend_path}")

    fact_accuracies = trend.get("fact_accuracies")
    facts = (
        fact_accuracies.get("facts")
        if isinstance(fact_accuracies, dict)
        else None
    )
    if facts is not None:
        if not isinstance(facts, list):
            raise TypeError(f"fact_accuracies.facts must be a list in {trend_path}")

        episodes = []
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

            timeline = [int(accuracy > 0) for accuracy in accuracies]
            for start in range(1, checkpoint_count - 1):
                if timeline[start - 1] != 1 or timeline[start] != 0:
                    continue

                end = start
                while end + 1 < checkpoint_count and timeline[end + 1] == 0:
                    end += 1
                if end + 1 < checkpoint_count and timeline[end + 1] == 1:
                    episodes.append(
                        (
                            end - start + 1,
                            fact_index,
                            start,
                            timeline,
                        )
                    )

        episodes.sort(key=lambda episode: (-episode[0], episode[1], episode[2]))
        return [episode[3] for episode in episodes[:TOP_OBLIVION_FACT_COUNT]]

    # Older trend files may not contain the complete fact-accuracy matrix.
    # Their stored examples are still useful, even if fewer than ten exist.
    oblivion_time = trend.get("oblivion_time")
    stored_episodes = (
        oblivion_time.get("top_oblivion_facts")
        if isinstance(oblivion_time, dict)
        else None
    )
    if not isinstance(stored_episodes, list):
        raise TypeError(
            f"{trend_path} has neither fact_accuracies.facts nor "
            "oblivion_time.top_oblivion_facts"
        )

    episodes = []
    for episode_index, episode in enumerate(stored_episodes):
        if not isinstance(episode, dict):
            raise TypeError(
                f"top_oblivion_facts[{episode_index}] must be an object in "
                f"{trend_path}"
            )
        timeline = episode.get("timeline")
        if not isinstance(timeline, list) or len(timeline) != checkpoint_count:
            raise ValueError(
                f"top_oblivion_facts[{episode_index}].timeline must have "
                f"{checkpoint_count} values in {trend_path}"
            )
        episodes.append(
            (
                episode.get("oblivion_time", 0),
                episode.get("fact_index", episode_index),
                episode_index,
                [int(value) for value in timeline],
            )
        )

    episodes.sort(key=lambda episode: (-episode[0], episode[1], episode[2]))
    return [episode[3] for episode in episodes[:TOP_OBLIVION_FACT_COUNT]]


@_isolated_matplotlib_state
def plot_top_oblivion_facts(paths, output_path):
    """Plot the ten longest oblivion episodes as a model-by-dataset heatmap."""
    trends = {}
    for trend_path in paths:
        family = trend_path.parent.parent.name
        dataset = trend_path.parent.name
        key = (family, dataset)
        if family in HISTOGRAM_MODEL_FAMILIES and dataset in HISTOGRAM_DATASETS:
            if key in trends:
                raise ValueError(
                    f"Multiple {TREND_FILENAME} files found for {family}/{dataset}"
                )
            trends[key] = (trend_path, load_trend(trend_path))

    plt.style.use(["science", "nature"])
    fig, axes = plt.subplots(
        nrows=len(HISTOGRAM_MODEL_FAMILIES),
        ncols=len(HISTOGRAM_DATASETS),
        figsize=(7.0, 1.4 * len(HISTOGRAM_MODEL_FAMILIES)),
        squeeze=False,
    )
    recall_cmap = matplotlib.colors.ListedColormap(["black", "white"])

    for row, family in enumerate(HISTOGRAM_MODEL_FAMILIES):
        for column, dataset in enumerate(HISTOGRAM_DATASETS):
            ax = axes[row, column]
            trend_entry = trends.get((family, dataset))
            matrix = []
            checkpoint_labels = []
            if trend_entry is not None:
                trend_path, trend = trend_entry
                matrix = top_oblivion_timelines(
                    trend,
                    trend_path,
                )
                checkpoint_labels = compact_checkpoint_tick_labels(trend)
                if family == "results_k2_horizon_checkpoints":
                    if checkpoint_labels and checkpoint_labels[0] == "mid":
                        checkpoint_labels[0] = "Mid"
                    if checkpoint_labels and checkpoint_labels[-1] == "final":
                        checkpoint_labels[-1] = "Final"

            if matrix:
                ax.imshow(
                    matrix,
                    cmap=recall_cmap,
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                    aspect="auto",
                )
                checkpoint_count = len(matrix[0])
                ax.set_xlim(-0.5, checkpoint_count - 0.5)
                ax.set_ylim(TOP_OBLIVION_FACT_COUNT - 0.5, -0.5)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No oblivion episodes",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=7,
                )
                ax.set_xlim(-0.5, max(len(checkpoint_labels), 1) - 0.5)
                ax.set_ylim(TOP_OBLIVION_FACT_COUNT - 0.5, -0.5)

            dataset_name = DATASET_ALIASES.get(
                dataset,
                dataset.replace("_", " "),
            )
            if row == 0:
                ax.set_title(dataset_name)
            if column == 0:
                ax.set_ylabel("fact")
            if row == len(HISTOGRAM_MODEL_FAMILIES) - 1:
                ax.set_xlabel("checkpoint")

            ax.set_xticks(range(len(checkpoint_labels)))
            ax.set_xticklabels(
                checkpoint_labels,
                rotation=90,
                fontsize=4,
                linespacing=0.75,
            )
            ax.set_yticks([])
            ax.minorticks_off()
            ax.tick_params(axis="x", length=0, pad=1)
            ax.tick_params(top=False, right=False)
            ax.grid(False)

    fig.subplots_adjust(
        left=0.12,
        right=0.97,
        bottom=0.10,
        top=0.90,
        wspace=0.08,
        hspace=0.30,
    )

    for row, family in enumerate(HISTOGRAM_MODEL_FAMILIES):
        panel = axes[row, 0]
        bottom = panel.get_position().y0
        top = panel.get_position().y1
        fig.text(
            0.07,
            (bottom + top) / 2,
            MODEL_FAMILY_ALIASES[family],
            ha="center",
            va="center",
            rotation=90,
            fontsize=10,
        )

    save_plot(fig, output_path)
    plt.close(fig)


@_isolated_matplotlib_state
def plot_histogram_rollouts(trend_path):
    trend = load_trend(trend_path)

    buckets = trend["oblivion_time"][
        "correct_rollouts_after_oblivion_bucket_mean"
    ][:-1]
    stds = trend["oblivion_time"]["correct_rollouts_after_oblivion_bucket_std"][
        :-1
    ]

    plt.style.use(["science", "nature"])
    fig = plt.figure(figsize=(3, 1.5))

    x_labels = [str(i) for i in range(1, len(buckets) + 1)]
    bar = plt.bar(
        x_labels,
        height=buckets,
        yerr=stds,
        capsize=2,
        ecolor="black",
        error_kw={"elinewidth": 0.6, "capthick": 0.6},
    )
    plt.bar_label(
        bar,
        labels=[f"{bucket:.1f}" for bucket in buckets],
        label_type="edge",
        color="black",
        fontsize=5,
        padding=2,
    )

    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.gca().spines["left"].set_visible(False)
    plt.gca().set_yticks([])  # Remove y ticks

    plt.title("Correct rollouts after oblivion time")

    plt.tick_params(
        axis="x",  # changes apply to the x-axis
        which="both",  # both major and minor ticks are affected
        bottom=False,  # ticks along the bottom edge are off
        top=False,  # ticks along the top edge are off
    )
    plt.tight_layout()

    output_path = output_path_for(trend_path, TRAILING_GROUP_FILENAME)
    save_plot(fig, output_path)

    plt.close(fig)


@_isolated_matplotlib_state
def plot_histogram_trailing_group(trend_path):
    trend = load_trend(trend_path)

    buckets = trend["oblivion_time"][
        "trailing_correct_group_length_bucket_mean"
    ][:-1]
    stds = trend["oblivion_time"]["trailing_correct_group_length_bucket_std"][
        :-1
    ]

    plt.style.use(["science", "nature"])
    fig = plt.figure(figsize=(3, 1.5))

    x_labels = [str(i) for i in range(1, len(buckets) + 1)]
    bar = plt.bar(
        x_labels,
        height=buckets,
        yerr=stds,
        capsize=2,
        ecolor="black",
        error_kw={"elinewidth": 0.6, "capthick": 0.6},
    )
    plt.bar_label(
        bar,
        labels=[f"{bucket:.1f}" for bucket in buckets],
        label_type="edge",
        color="black",
        fontsize=5,
        padding=2,
    )

    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.gca().spines["left"].set_visible(False)
    plt.gca().set_yticks([])  # Remove y ticks

    plt.title("Consecutive correct checkpoints after oblivion time")

    plt.tick_params(
        axis="x",  # changes apply to the x-axis
        which="both",  # both major and minor ticks are affected
        bottom=False,  # ticks along the bottom edge are off
        top=False,  # ticks along the top edge are off
    )
    plt.tight_layout()

    output_path = output_path_for(trend_path, ROLLOUTS_FILENAME)
    save_plot(fig, output_path)

    plt.close(fig)


def main(args):
    if args.all:
        paths = trend_files(args.directory)
    elif args.directory.is_dir():
        paths = sorted(args.directory.glob(f"*/{TREND_FILENAME}"))
        if not paths:
            paths = [trend_file(args.directory)]
    else:
        paths = [trend_file(args.directory)]

    if not paths:
        raise FileNotFoundError(
            f"No {TREND_FILENAME} files found under {args.directory}"
        )

    if args.plot == "top-oblivion":
        output_path = combined_output_path(
            args.directory, paths, TOP_OBLIVION_FACTS_FILENAME,
        )
        plot_top_oblivion_facts(paths, output_path)
        return

    for path in paths:
        plot_histogram_rollouts(path)
        if not args.all:
            plot_histogram_trailing_group(path)

    histogram_output_path = combined_output_path(
        args.directory,
        paths,
        PLOT_FILENAME,
    )
    plot_histogram(paths, histogram_output_path)

    top_oblivion_output_path = combined_output_path(
        args.directory,
        paths,
        TOP_OBLIVION_FACTS_FILENAME,
    )
    plot_top_oblivion_facts(paths, top_oblivion_output_path)

    output_path = combined_output_path(
        args.directory,
        paths,
        TRAJECTORY_DISTRIBUTION_FILENAME,
    )
    plot_trajectory_distribution(paths, output_path)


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
            f"Recursively search --directory for {TREND_FILENAME} files, save "
            "the individual histograms in their corresponding directories, "
            "and save one combined trajectory plot in --directory."
        ),
    )
    parser.add_argument(
        "--plot", choices=("top-oblivion", "all"), default="top-oblivion",
        help="Generate Figure 4 only, or all available diagnostic figures.",
    )

    args = parser.parse_args()
    main(args)
