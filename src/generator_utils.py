from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import AutoTokenizer


def build_greedy_first_sampling_params(
    sampling_params: Any,
    num_rollouts: int,
    max_tokens: int,
    rollout_offset: int = 0,
) -> list[Any]:
    """Return a deterministic slice of greedy-first rollout parameters.

    Global rollout slot 0 is greedy. Later slots sample with temperature 1 and
    seed global_rollout_index - 1 so independently generated offset blocks
    exactly match slices of a single larger rollout pool.
    """
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be at least 1")
    if rollout_offset < 0:
        raise ValueError("rollout_offset must be non-negative")

    greedy_params = copy.deepcopy(sampling_params)
    greedy_params.temperature = 0
    greedy_params.top_p = 1
    greedy_params.top_k = 0
    greedy_params.n = 1
    greedy_params.max_tokens = max_tokens

    total_rollouts = rollout_offset + num_rollouts
    rollout_sampling_params = [greedy_params]
    for seed in range(total_rollouts - 1):
        param = copy.deepcopy(greedy_params)
        param.temperature = 1
        param.seed = seed
        rollout_sampling_params.append(param)
    return rollout_sampling_params[rollout_offset:]


def expand_rollout_inputs(
    model_input: list[str], rollout_sampling_params: list[Any]
) -> tuple[list[str], list[Any]]:
    """Repeat prompts so each prompt is generated with every rollout config."""
    return (
        [
            prompt
            for prompt in model_input
            for _ in range(len(rollout_sampling_params))
        ],
        rollout_sampling_params * len(model_input),
    )


def load_dataset(data_dir: str, dataset: str) -> list[dict[str, Any]]:
    """Read a named JSON dataset from ``data_dir``.

    Callers pass logical dataset names, so this helper centralizes the
    ``<name>.json`` convention and returns the list of sample dictionaries used by
    both generation and judging.
    """
    dataset_path = os.path.join(data_dir, dataset + ".json")
    with Path(dataset_path).open("r", encoding="utf-8") as fp:
        return json.load(fp)


def get_sample_key(
    sample: dict[str, Any],
) -> tuple[str, Any] | tuple[str, tuple[str, ...], Any]:
    """Build a stable identity key for excluding the active sample from few-shots.

    Dataset IDs are preferred when available. For ad hoc records without IDs, the
    question text plus answer gives a deterministic fallback that still groups
    rephrasings of the same item together.
    """
    from src.common import get_sample_questions

    if sample.get("id") is not None:
        return ("id", sample["id"])
    return ("qa", tuple(get_sample_questions(sample)), sample.get("answer"))


def is_same_sample(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Return whether two records should be treated as the same training example.

    The ID/key comparison handles normal records; the explicit question-answer
    comparison preserves behavior for records that may differ in metadata but
    represent the same prompt target.
    """
    from src.common import get_sample_questions

    return get_sample_key(left) == get_sample_key(right) or (
        get_sample_questions(left) == get_sample_questions(right)
        and left.get("answer") == right.get("answer")
    )


def get_few_shot_samples(
    dataset: list[dict[str, Any]],
    sample: dict[str, Any],
    few_shot_examples: int,
) -> list[dict[str, Any]]:
    """Select deterministic few-shot examples after the current sample.

    Starting just after the current item avoids always drawing examples from the
    head of the dataset, while the wraparound scan keeps selection stable and
    skips duplicate records that would leak the target answer into the prompt.
    """
    if few_shot_examples <= 0 or not dataset:
        return []

    sample_key = get_sample_key(sample)
    start = 0
    for index, candidate in enumerate(dataset):
        if get_sample_key(candidate) == sample_key:
            start = index + 1
            break

    examples = []
    for offset in range(len(dataset)):
        candidate = dataset[(start + offset) % len(dataset)]
        if is_same_sample(candidate, sample):
            continue
        examples.append(candidate)
        if len(examples) == few_shot_examples:
            break

    return examples


def get_random_question(sample: dict[str, Any]) -> str:
    """Choose one phrasing to represent a sample in few-shot context.

    Sampling a single phrasing keeps examples with many rewordings from taking
    disproportionate space in the prompt.
    """
    from src.common import get_sample_questions

    return random.choice(get_sample_questions(sample))


def format_base_prompt(
    instructions: str, question: str, few_shot_samples: list[dict[str, Any]]
) -> str:
    """Build the plain-text question-answer prompt for base model generation.

    Few-shot answers are trimmed to the first semicolon-separated alias so the
    examples demonstrate concise answering rather than listing every accepted
    reference.
    """
    parts = [instructions]
    for sample in few_shot_samples:
        parts.append(
            "Question: {question}\nAnswer: {answer}".format(
                question=str(get_random_question(sample)).strip(),
                answer=str(sample["answer"]).split(";", 1)[0].strip(),
            )
        )
    parts.append(f"Question: {question}\nAnswer:")
    return "\n".join(parts)


def format_chat_messages(
    system_prompt: str,
    question: str,
    few_shot_samples: list[dict[str, Any]],
    add_system_prompt: bool = True,
    model_type: str | None = None,
) -> list[dict[str, str]]:
    """Build role/content messages equivalent to the base prompt transcript.

    Keeping chat messages as structured dictionaries lets chat-tokenizer callers
    apply their templates directly instead of reparsing a rendered text prompt.
    """
    messages = []
    if add_system_prompt:
        messages.append(
            {
                "role": "system",
                "content": system_prompt,
            }
        )
    for sample in few_shot_samples:
        assistant_message = {
            "role": "assistant",
            "content": str(sample["answer"]).split(";", 1)[0].strip(),
        }
        if model_type == "k2_horizon":
            assistant_message["think"] = ""
        messages.extend(
            [
                {
                    "role": "user",
                    "content": str(get_random_question(sample)).strip(),
                },
                assistant_message,
            ]
        )
    messages.append({"role": "user", "content": question})
    return messages


def prepare_base_model_input(
    dataset: list[dict[str, Any]],
    few_shot_examples: int,
    few_shot_dataset: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Expand dataset records into a flat list of generation prompts.

    Each question phrasing becomes its own prompt while still sharing the sample's
    answer metadata. The flattened order is intentionally mirrored by
    ``build_prompt_indices`` for distributed result reconstruction.
    """

    from src.common import get_sample_questions

    model_input = []
    few_shot_dataset = dataset if few_shot_dataset is None else few_shot_dataset
    for sample in dataset:
        system_prompt = "Answer directly and concisely."
        few_shot_samples = get_few_shot_samples(
            few_shot_dataset, sample, few_shot_examples
        )

        # handle case where we have multiple rephrasings
        questions = get_sample_questions(sample)
        for question in questions:
            # system\nQ:...\nA:...\nQ:...\nA:
            chat = format_base_prompt(system_prompt, question, few_shot_samples)
            model_input.append(chat)
    return model_input


def prepare_chat_model_input(
    dataset: list[dict[str, Any]],
    few_shot_examples: int,
    tokenizer: AutoTokenizer,
    enable_thinking: bool,
    add_system_prompt: bool = True,
    few_shot_dataset: list[dict[str, Any]] | None = None,
    model_type: str | None = None,
    reasoning_effort: str | None = None,
) -> list[str]:

    from src.common import get_sample_questions

    model_input = []
    few_shot_dataset = dataset if few_shot_dataset is None else few_shot_dataset
    for sample in dataset:
        system_prompt = "Answer directly and concisely."
        few_shot_samples = get_few_shot_samples(
            few_shot_dataset, sample, few_shot_examples
        )
        questions = get_sample_questions(sample)
        for question in questions:
            messages = format_chat_messages(
                system_prompt,
                question,
                few_shot_samples,
                add_system_prompt=add_system_prompt,
                model_type=model_type,
            )
            template_options = {}
            if reasoning_effort is not None:
                template_options["reasoning_effort"] = reasoning_effort
            chat = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=enable_thinking,
                **template_options,
            )
            model_input.append(chat)
    return model_input


def get_base_correct(path: str) -> list[dict[str, Any]]:
    with open(path, "r") as fp:
        base_answers = json.load(fp)

    base_answers = base_answers["samples"]
    entries_to_skip = (
        "model_answer",
        "result",
        "discovered_attempt",
        "attempts",
    )
    correct_facts = []
    for sample in base_answers:
        if sample["result"]:
            correct_facts.append(
                {
                    k: v
                    for k, v in sample.items()
                    if not any([k == entry for entry in entries_to_skip])
                }
            )

    return correct_facts
