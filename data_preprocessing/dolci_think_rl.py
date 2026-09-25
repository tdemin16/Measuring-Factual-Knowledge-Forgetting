"""Build a 10k math SFT subset from allenai/Dolci-Think-RL-7B."""

import re
from pathlib import Path
from typing import Any

from datasets import load_dataset
from math_verify import parse, verify


DATASET_NAME = "allenai/Dolci-Think-RL-7B"
DATASET_SPLIT = "train"
OUTPUT_PATH = Path("data/dolci_think_subset.parquet")
NUM_SAMPLES = 10_000
NUM_PROC = 8
SEED = 42
USER_PREFIX_RE = re.compile(r"^\s*user:\s*", re.IGNORECASE)


def is_math_example(example: dict[str, Any]) -> bool:
    tags = example.get("dataset")
    if isinstance(tags, str):
        return tags.lower() == "math"
    if not isinstance(tags, (list, tuple)):
        return False
    return any(str(tag).lower() == "math" for tag in tags)


def parse_references(ground_truth: Any) -> list[list[Any]]:
    if not isinstance(ground_truth, (list, tuple)):
        return []

    parsed_references = []
    for reference in ground_truth:
        if not isinstance(reference, str) or not reference.strip():
            continue
        try:
            parsed = parse(reference)
        except Exception:
            continue
        if parsed:
            parsed_references.append(parsed)
    return parsed_references


def rollout_is_correct(
    rollout: str, parsed_references: list[list[Any]]
) -> bool:
    try:
        parsed_rollout = parse(rollout)
    except Exception:
        return False
    if not parsed_rollout:
        return False

    for parsed_reference in parsed_references:
        try:
            if verify(parsed_reference, parsed_rollout):
                return True
        except Exception:
            continue
    return False


def shortest_correct_rollout(
    outputs: Any, parsed_references: list[list[Any]]
) -> str | None:
    if not isinstance(outputs, (list, tuple)):
        return None

    correct_rollouts = []
    for index, output in enumerate(outputs):
        if not isinstance(output, str):
            continue
        rollout = output.strip()
        if rollout and rollout_is_correct(rollout, parsed_references):
            correct_rollouts.append((len(rollout), index, rollout))

    if not correct_rollouts:
        return None
    return min(correct_rollouts)[2]


def normalize_prompt(prompt: Any) -> str:
    if not isinstance(prompt, str):
        return ""
    return USER_PREFIX_RE.sub("", prompt, count=1).strip()


def select_sft_content(example: dict[str, Any]) -> dict[str, Any]:
    prompt = normalize_prompt(example.get("prompt"))
    parsed_references = parse_references(example.get("ground_truth"))
    response = shortest_correct_rollout(
        example.get("outputs"), parsed_references
    )
    valid = bool(prompt and parsed_references and response)
    return {
        "prompt": prompt if valid else "",
        "response": response if valid else "",
        "valid": valid,
    }


def to_messages(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["response"]},
        ]
    }


def main() -> None:
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    source_count = len(dataset)

    math_dataset = dataset.filter(is_math_example, num_proc=NUM_PROC)
    math_count = len(math_dataset)

    selected = math_dataset.map(
        select_sft_content,
        remove_columns=math_dataset.column_names,
        num_proc=NUM_PROC,
        desc="Verifying Dolci math rollouts",
    )
    selected = selected.filter(
        lambda example: example["valid"],
        num_proc=NUM_PROC,
        desc="Dropping rows without a correct rollout",
    )
    eligible_count = len(selected)
    selected = selected.map(
        to_messages,
        remove_columns=selected.column_names,
        num_proc=NUM_PROC,
        desc="Formatting chat messages",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    selected.to_parquet(OUTPUT_PATH)

    print(f"Source rows: {source_count:,}")
    print(f"Math rows: {math_count:,}")
    print(f"Rejected math rows: {math_count - eligible_count:,}")
    print(f"Eligible math rows: {eligible_count:,}")
    print(f"Output rows: {len(selected):,}")
    print(f"Output path: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
