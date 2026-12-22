"""Shared bounded two-phase rollout generation and result metadata."""

from __future__ import annotations

import copy
from typing import Any

from src.common import (
    ANSWER_TEXT_STOPS,
    K2_REASONING_TERMINATORS,
    REASONING_TERMINATORS,
    strip_think,
)

GENERATION_POLICY_SCHEMA_VERSION = 1
NATURAL_FINISHED = "natural_finished"
FORCED_FINALIZED = "forced_finalized"
INVALID_EMPTY = "invalid_empty"
INVALID_LENGTH = "invalid_length"
K2_OPEN_TO_CLOSE = {
    "<ifm|think>": "</ifm|think>",
    "<ifm|think_fast>": "</ifm|think_fast>",
    "<ifm|think_faster>": "</ifm|think_faster>",
}


def _sample_questions(sample: dict[str, Any]) -> list[str]:
    if "question" in sample:
        return [sample["question"]]
    if "questions" in sample:
        return sample["questions"]
    raise KeyError("Expected sample to contain 'question' or 'questions'.")


def extract_natural_answer(
    response: str,
    model_type: str | None = None,
    prompt: str | None = None,
) -> str:
    """Extract the answer after the first applicable reasoning close marker.

    With no model type, retain the legacy behavior of accepting every known
    marker. For K2-Horizon, prefer the marker selected by the rendered prompt;
    this prevents a close token from another IFM reasoning mode from being
    treated as the answer boundary.
    """
    if model_type == "k2_horizon":
        if prompt and any(opening in prompt for opening in K2_OPEN_TO_CLOSE):
            terminators = (k2_reasoning_terminator(prompt),)
        else:
            terminators = K2_REASONING_TERMINATORS
    elif model_type is None:
        terminators = REASONING_TERMINATORS
    else:
        terminators = ("</think>",)
    return strip_think(response, terminators).strip()


def k2_reasoning_terminator(prompt: str | None = None) -> str:
    """Resolve the K2 close token matching the rendered reasoning mode."""
    if prompt:
        matches = [
            (prompt.rfind(opening), closing)
            for opening, closing in K2_OPEN_TO_CLOSE.items()
            if opening in prompt
        ]
        if matches:
            return max(matches, key=lambda match: match[0])[1]
    return "</ifm|think>"


def final_answer_cue(
    enable_thinking: bool,
    model_type: str | None = None,
    prompt: str | None = None,
) -> str:
    """Return the literal continuation cue for the selected prompting mode."""
    if model_type == "k2_horizon":
        return f"\n{k2_reasoning_terminator(prompt)}\nFinal answer:"
    return (
        "\n</think>\nFinal answer:"
        if enable_thinking
        else "\nFinal answer:"
    )


def generation_policy(
    phase_one_max_tokens: int,
    final_answer_max_tokens: int,
    enable_thinking: bool,
    model_type: str | None = None,
    prompt: str | None = None,
    defer_text_stops: bool = False,
) -> dict[str, Any]:
    """Build stable metadata identifying a rollout policy.

    ``deferred_text_stops`` is recorded only when enabled, so policies of
    earlier results are unchanged.
    """
    policy: dict[str, Any] = {
        "schema_version": GENERATION_POLICY_SCHEMA_VERSION,
        "phase_one_max_tokens": int(phase_one_max_tokens),
        "final_answer_max_tokens": int(final_answer_max_tokens),
        "enable_thinking": bool(enable_thinking),
        "cue": final_answer_cue(enable_thinking, model_type, prompt),
    }
    if defer_text_stops:
        policy["deferred_text_stops"] = list(ANSWER_TEXT_STOPS)
    return policy


def truncate_at_stops(text: str, stops: list[str] | tuple[str, ...]) -> str:
    """Cut text at the earliest stop string, as vLLM would, and strip it."""
    cut = min(
        (index for stop in stops if (index := text.find(stop)) != -1),
        default=len(text),
    )
    return text[:cut].strip()


def status_summary(
    status_batches: list[list[str | None]],
) -> dict[str, int | float]:
    """Count terminal statuses and report rates over completed rollouts."""
    flat = [
        status
        for statuses in status_batches
        for status in statuses
        if status is not None
    ]
    total = len(flat)
    summary: dict[str, int | float] = {"total": total}
    compact_names = {
        NATURAL_FINISHED: "natural",
        FORCED_FINALIZED: "forced",
        INVALID_EMPTY: "empty_invalid",
        INVALID_LENGTH: "length_invalid",
    }
    for status, name in compact_names.items():
        count = flat.count(status)
        summary[f"{name}_count"] = count
        summary[f"{name}_rate"] = count / total if total else 0.0
    return summary


def merge_status_summaries(
    *summaries: dict[str, Any],
) -> dict[str, int | float]:
    """Merge compact generation summaries and recompute their rates."""
    compact_names = (
        "natural",
        "forced",
        "empty_invalid",
        "length_invalid",
    )
    counts = {
        name: sum(int(summary.get(f"{name}_count", 0)) for summary in summaries)
        for name in compact_names
    }
    total = sum(counts.values())
    merged: dict[str, int | float] = {"total": total}
    for name, count in counts.items():
        merged[f"{name}_count"] = count
        merged[f"{name}_rate"] = count / total if total else 0.0
    return merged


def token_truncate(text: str, tokenizer: Any, max_tokens: int) -> str:
    """Truncate text to exactly the leading tokenizer-token budget."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.decode(
        token_ids[:max_tokens], skip_special_tokens=False
    )


def _generate(model, model_input, sampling_params, lora_request, use_tqdm):
    kwargs: dict[str, Any] = {"sampling_params": sampling_params}
    if lora_request is not None:
        kwargs["lora_request"] = lora_request
    return model.generate(model_input, use_tqdm=use_tqdm, **kwargs)


def generate_bounded_rollouts(
    model: Any,
    tokenizer: Any,
    model_input: list[str],
    sampling_params: list[Any],
    phase_one_max_tokens: int,
    final_answer_max_tokens: int,
    enable_thinking: bool,
    model_type: str | None = None,
    lora_request: Any = None,
    use_tqdm: bool = False,
    defer_text_stops: bool = False,
) -> tuple[list[list[str]], dict[str, int | float], int]:
    """Generate rollouts, force-finalizing only phase-one length stops.

    ``model_input`` is already expanded to one prompt per rollout, and the
    aligned sampling-parameter list contains each rollout's original seed and
    sampling configuration.

    With ``defer_text_stops``, the plain-text stops in ``ANSWER_TEXT_STOPS``
    are removed from phase one, so they cannot end generation inside
    reasoning, and are applied to the extracted natural answer instead. The
    forced-final continuation already starts after reasoning and keeps them.
    """
    if len(model_input) != len(sampling_params):
        raise ValueError("Expected one sampling configuration per rollout.")

    phase_one_params = [copy.deepcopy(params) for params in sampling_params]
    deferred_stops: list[list[str]] = []
    for params in phase_one_params:
        params.max_tokens = phase_one_max_tokens
        params.n = 1
        stops = list(getattr(params, "stop", None) or [])
        if defer_text_stops:
            deferred_stops.append([s for s in stops if s in ANSWER_TEXT_STOPS])
            params.stop = [s for s in stops if s not in ANSWER_TEXT_STOPS]
        else:
            deferred_stops.append([])

    phase_one_outputs = _generate(
        model,
        model_input,
        phase_one_params,
        lora_request,
        use_tqdm,
    )
    answers: list[list[str]] = [[""] for _ in model_input]
    statuses: list[list[str]] = [[INVALID_EMPTY] for _ in model_input]
    continuation_prompts = []
    continuation_prompt_by_index: dict[int, str] = {}
    continuation_params = []
    continuation_indexes = []
    didnt_finish = 0

    for index, output in enumerate(phase_one_outputs):
        candidate = output.outputs[0] if output.outputs else None
        raw_text = candidate.text if candidate is not None else ""
        finish_reason = (
            candidate.finish_reason if candidate is not None else "abort"
        )
        if finish_reason in ("length", "abort"):
            didnt_finish += 1

        if finish_reason == "length":
            truncated = token_truncate(
                raw_text, tokenizer, phase_one_max_tokens
            )
            continuation_prompt = (
                model_input[index]
                + truncated
                + final_answer_cue(
                    enable_thinking, model_type, model_input[index]
                )
            )
            continuation_prompts.append(continuation_prompt)
            continuation_prompt_by_index[index] = continuation_prompt
            params = copy.deepcopy(sampling_params[index])
            params.max_tokens = final_answer_max_tokens
            params.n = 1
            continuation_params.append(params)
            continuation_indexes.append(index)
            continue

        prompt = model_input[index]
        if deferred_stops[index] and model_type == "k2_horizon":
            # K2 can emit a different close marker from the one in its prompt.
            prompt = None
        answer = extract_natural_answer(raw_text, model_type=model_type, prompt=prompt)
        if deferred_stops[index]:
            answer = truncate_at_stops(answer, deferred_stops[index])
        answers[index] = [answer]
        statuses[index] = [
            NATURAL_FINISHED if answer else INVALID_EMPTY
        ]

    if continuation_prompts:
        continuation_outputs = _generate(
            model,
            continuation_prompts,
            continuation_params,
            lora_request,
            use_tqdm,
        )
        for index, output in zip(
            continuation_indexes, continuation_outputs
        ):
            candidate = output.outputs[0] if output.outputs else None
            answer = extract_natural_answer(
                candidate.text if candidate is not None else "",
                model_type=model_type,
                prompt=continuation_prompt_by_index[index],
            )
            finish_reason = (
                candidate.finish_reason if candidate is not None else "abort"
            )
            answers[index] = [answer]
            if not answer:
                status = INVALID_EMPTY
            elif finish_reason == "length":
                status = INVALID_LENGTH
            else:
                status = FORCED_FINALIZED
            statuses[index] = [status]

    return answers, status_summary(statuses), didnt_finish


def empty_rollout_grid(
    dataset: list[dict[str, Any]], num_rollouts: int
) -> list[list[None]]:
    """Allocate one aligned slot for every sample/question/rollout."""
    return [
        [None] * (len(_sample_questions(sample)) * num_rollouts)
        for sample in dataset
    ]


def normalize_rollout_grid(
    dataset: list[dict[str, Any]],
    num_rollouts: int,
    existing: list[list[Any]] | None,
) -> list[list[Any]]:
    """Copy an existing ragged grid into the expected aligned shape."""
    grid: list[list[Any]] = empty_rollout_grid(dataset, num_rollouts)
    if existing is None:
        return grid
    for sample_index, values in enumerate(existing[: len(grid)]):
        limit = min(len(values), len(grid[sample_index]))
        grid[sample_index][:limit] = values[:limit]
    return grid


def completed_prompt_indexes(
    answers_by_sample: list[list[str | None]],
    prompt_indices: list[tuple[int, int, int]],
    num_rollouts: int,
) -> set[int]:
    """Return prompts whose answer slots are all present."""
    completed = set()
    for prompt_index in range(len(prompt_indices) // num_rollouts):
        for rollout_index in range(num_rollouts):
            sample_index, question_index, _ = prompt_indices[
                prompt_index * num_rollouts + rollout_index
            ]
            slot_index = question_index * num_rollouts + rollout_index
            if answers_by_sample[sample_index][slot_index] is None:
                break
        else:
            completed.add(prompt_index)
    return completed


def policy_matches(payload: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Return whether a result was produced by the expected generation policy."""
    return payload.get("generation_policy") == expected
