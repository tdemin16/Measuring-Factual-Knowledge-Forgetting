from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

RESULT_KEYS = ("samples", "result", "results")


# These labels are deliberately kept as exact tuples.  A trend artifact's
# checkpoint order is part of the analysis contract: accepting a partial or
# reordered sequence here could silently assign a checkpoint to the wrong
# training stage.
OLMO_CHECKPOINT_LABELS = (
    "Base",
    "1000",
    "6000",
    "11000",
    "16000",
    "21000",
    "26000",
    "31000",
    "36000",
    "41000",
    "43000",
    "SFT",
    "DPO",
    "0025",
    "0175",
    "0325",
    "0475",
    "0625",
    "0775",
    "0925",
    "1075",
    "1225",
    "1375",
    "Olmo-3-7B-Think",
)

SMOLLM3_CHECKPOINT_LABELS = (
    "lc-4k-to-32k-step-4000",
    "lc-4k-to-32k-step-8000",
    "lc-4k-to-32k-step-12000",
    "lc-4k-to-32k-step-16000",
    "lc-4k-to-32k-step-20000",
    "lc-32k-to-64k-step-4000",
    "lc-32k-to-64k-step-8000",
    "lc-32k-to-64k-step-12000",
    "lc-32k-to-64k-step-16000",
    "lc-32k-to-64k-step-20000",
    "it-mid-training",
    "it-SFT",
    "it-soup-APO",
    "it-LC-expert",
    "SmolLM3-3B",
)

K2_CHECKPOINT_LABELS = (
    "mid_4_10000",
    "rl_math",
    "rl_code1",
    "rl_code2",
    "rl_search",
    "rl_tool-use",
    "rl_merged",
    "sft_1_2000",
    "sft_1_4000",
    "sft_1_6000",
    "sft_1_8000",
    "sft_1_10000",
    "sft_2_1000",
    "sft_2_2000",
    "sft_2_2500",
    "main",
)


@dataclass(frozen=True)
class MacroStage:
    """A contiguous, named subset of a validated checkpoint trajectory."""

    name: str
    labels: tuple[str, ...]
    indices: tuple[int, ...]

    @property
    def checkpoint_count(self) -> int:
        """Return the number of checkpoints in this stage."""
        return len(self.indices)

    @property
    def m(self) -> int:
        """Alias for the checkpoint count used by the variance estimator."""
        return self.checkpoint_count


# The values are ordered stage specifications.  The key is the complete,
# exact checkpoint-label sequence, which makes the map model-specific without
# relying on a directory name or an inferred substring match.
MACRO_STAGE_LABELS_BY_CHECKPOINT_LABELS: dict[
    tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]
] = {
    OLMO_CHECKPOINT_LABELS: (
        ("base", ("Base",)),
        (
            "sft",
            (
                "1000",
                "6000",
                "11000",
                "16000",
                "21000",
                "26000",
                "31000",
                "36000",
                "41000",
                "43000",
            ),
        ),
        ("dpo", ("SFT", "DPO")),
        (
            "rlvr",
            (
                "0025",
                "0175",
                "0325",
                "0475",
                "0625",
                "0775",
                "0925",
                "1075",
                "1225",
                "1375",
            ),
        ),
        ("final", ("Olmo-3-7B-Think",)),
    ),
    SMOLLM3_CHECKPOINT_LABELS: (
        (
            "lc_4k_32k",
            (
                "lc-4k-to-32k-step-4000",
                "lc-4k-to-32k-step-8000",
                "lc-4k-to-32k-step-12000",
                "lc-4k-to-32k-step-16000",
                "lc-4k-to-32k-step-20000",
            ),
        ),
        (
            "lc_32k_64k",
            (
                "lc-32k-to-64k-step-4000",
                "lc-32k-to-64k-step-8000",
                "lc-32k-to-64k-step-12000",
                "lc-32k-to-64k-step-16000",
                "lc-32k-to-64k-step-20000",
            ),
        ),
        ("mid", ("it-mid-training",)),
        ("sft", ("it-SFT",)),
        ("apo", ("it-soup-APO",)),
        ("lc_expert", ("it-LC-expert",)),
        ("final", ("SmolLM3-3B",)),
    ),
    K2_CHECKPOINT_LABELS: (
        ("mid", ("mid_4_10000",)),
        (
            "rl",
            (
                "rl_math",
                "rl_code1",
                "rl_code2",
                "rl_search",
                "rl_tool-use",
                "rl_merged",
            ),
        ),
        (
            "sft_1",
            (
                "sft_1_2000",
                "sft_1_4000",
                "sft_1_6000",
                "sft_1_8000",
                "sft_1_10000",
            ),
        ),
        ("sft_2", ("sft_2_1000", "sft_2_2000", "sft_2_2500")),
        ("final", ("main",)),
    ),
}

# Convenient model-keyed view for callers that need to inspect the expected
# schema before loading an artifact.  The checkpoint-label keyed map above is
# the source of truth used by ``macro_stage_partition``.
MACRO_STAGE_LABELS = {
    "olmo": MACRO_STAGE_LABELS_BY_CHECKPOINT_LABELS[OLMO_CHECKPOINT_LABELS],
    "smollm3": MACRO_STAGE_LABELS_BY_CHECKPOINT_LABELS[
        SMOLLM3_CHECKPOINT_LABELS
    ],
    "k2": MACRO_STAGE_LABELS_BY_CHECKPOINT_LABELS[K2_CHECKPOINT_LABELS],
}

_MODEL_ALIASES = {
    "olmo": "olmo",
    "olmo-3": "olmo",
    "olmo-3-7b": "olmo",
    "olmo-3-7b-think": "olmo",
    "results_olmo_checkpoints": "olmo",
    "smollm3": "smollm3",
    "smollm3-3b": "smollm3",
    "results_smollm3_checkpoints": "smollm3",
    "k2": "k2",
    "k2_horizon": "k2",
    "k2-horizon": "k2",
    "k2-horizon-7b": "k2",
    "k2_horizon_7b": "k2",
    "ifm__k2-horizon-7b": "k2",
    "results_k2_horizon_checkpoints": "k2",
}


def _coerce_checkpoint_labels(
    checkpoint_labels: Sequence[str],
) -> tuple[str, ...]:
    """Validate and normalize checkpoint labels without changing their order."""
    if isinstance(checkpoint_labels, str):
        raise TypeError("checkpoint_labels must be a sequence of labels, not a string")
    labels = tuple(checkpoint_labels)
    if not all(isinstance(label, str) for label in labels):
        raise TypeError("checkpoint_labels must contain only strings")
    return labels


def normalize_macro_stage_model(model: str) -> str:
    """Return the canonical stage-map key for a supported model identifier."""
    if not isinstance(model, str):
        raise TypeError("model must be a string")
    key = model.strip().lower().replace("/", "_")
    try:
        return _MODEL_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(_MODEL_ALIASES))
        raise ValueError(
            f"Unsupported macro-stage model {model!r}; expected one of {supported}"
        ) from exc


def identify_macro_stage_model(
    checkpoint_labels: Sequence[str],
) -> str:
    """Identify a trajectory model from its complete exact label sequence.

    The full sequence must match one of the existing trend artifacts.  This
    prevents a similarly named or truncated trajectory from being accepted by
    downstream estimators.
    """
    labels = _coerce_checkpoint_labels(checkpoint_labels)
    for model, expected in (
        ("olmo", OLMO_CHECKPOINT_LABELS),
        ("smollm3", SMOLLM3_CHECKPOINT_LABELS),
        ("k2", K2_CHECKPOINT_LABELS),
    ):
        if labels == expected:
            return model
    raise ValueError(
        "Unsupported checkpoint_labels sequence for macro-stage partition; "
        "expected the exact Olmo, SmolLM3, or K2 trend labels"
    )


def validate_macro_stage_labels(
    checkpoint_labels: Sequence[str], model: str | None = None
) -> str:
    """Validate exact labels and optional model identity, returning its key."""
    labels = _coerce_checkpoint_labels(checkpoint_labels)
    identified_model = identify_macro_stage_model(labels)
    if model is None:
        return identified_model
    expected_model = normalize_macro_stage_model(model)
    if identified_model != expected_model:
        raise ValueError(
            "checkpoint_labels do not match the requested model: "
            f"requested {expected_model!r}, identified {identified_model!r}"
        )
    return expected_model


def macro_stage_partition(
    checkpoint_labels: Sequence[str], model: str | None = None
) -> dict[str, MacroStage]:
    """Return the validated contiguous macro stages for a trend trajectory.

    Stage indices are zero-based indices into ``checkpoint_labels``.  Every
    stage is returned, including one- and two-checkpoint stages; callers of
    the primary estimator can apply the plan's ``m >= 3`` filter via
    ``stage.checkpoint_count`` without losing the complete partition.
    """
    labels = _coerce_checkpoint_labels(checkpoint_labels)
    model_key = validate_macro_stage_labels(labels, model)
    specifications = MACRO_STAGE_LABELS[model_key]
    partition: dict[str, MacroStage] = {}
    cursor = 0
    for name, stage_labels in specifications:
        end = cursor + len(stage_labels)
        if labels[cursor:end] != stage_labels:
            # This should be unreachable after full-sequence validation, but
            # keeps the invariant local if the constants are edited later.
            raise ValueError(
                f"Invalid {model_key} macro-stage specification for {name!r}"
            )
        partition[name] = MacroStage(
            name=name,
            labels=stage_labels,
            indices=tuple(range(cursor, end)),
        )
        cursor = end
    if cursor != len(labels):
        raise ValueError(
            f"Macro-stage partition covered {cursor} labels, expected {len(labels)}"
        )
    return partition


def macro_stage_map(
    checkpoint_labels: Sequence[str], model: str | None = None
) -> dict[str, MacroStage]:
    """Backward-compatible descriptive alias for ``macro_stage_partition``."""
    return macro_stage_partition(checkpoint_labels, model)


def require_compatible_generation_policies(
    named_payloads: list[tuple[str, dict[str, Any]]],
) -> None:
    """Reject analyses that combine legacy or differently generated results."""
    if not named_payloads:
        return
    reference_name, reference_payload = named_payloads[0]
    reference_policy = reference_payload.get("generation_policy")
    if reference_policy is None:
        raise ValueError(f"{reference_name} has no generation_policy metadata")
    for name, payload in named_payloads[1:]:
        policy = payload.get("generation_policy")
        if policy != reference_policy:
            raise ValueError(
                "Mixed generation policies are not comparable: "
                f"{reference_name}={reference_policy!r}, {name}={policy!r}"
            )


def model_name_from_path(path: Path) -> str:
    stem = path.name.removesuffix(".json")
    stem = stem.removesuffix(".post_trained").removesuffix(".base")
    return stem.split("__")[-1]


def is_mtfkp_result_path(path: Path, output_filename: str) -> bool:
    return path.name != output_filename and (
        path.name.endswith(".post_trained.json")
        or path.name.endswith(".base.json")
        or path.name.endswith(".fine_tuned.json")
    )


def looks_like_result_json(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    return isinstance(payload, dict) and any(
        key in payload for key in RESULT_KEYS
    )


def result_paths_from_directory(
    directory: Path, output_filename: str
) -> list[Path]:
    result_paths = []
    for path in sorted(directory.glob("*.json")):
        if not is_mtfkp_result_path(
            path, output_filename
        ) or not looks_like_result_json(path):
            continue
        result_paths.append(path)
    return result_paths


def load_results(
    path: Path,
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)

    if "samples" in payload:
        samples = payload["samples"]
        if not isinstance(samples, list):
            raise TypeError(
                f"{path} samples field is {type(samples).__name__}, expected list"
            )
        results = [sample["result"] for sample in samples]
    elif "results" in payload:
        results = payload["results"]
        samples = payload.get("data", [])
    elif "result" in payload:
        results = payload["result"]
        samples = payload.get("data", [])
    else:
        raise KeyError(
            f"{path} does not contain a 'samples', 'result', or 'results' list"
        )

    if not isinstance(results, list):
        raise TypeError(
            f"{path} result field is {type(results).__name__}, expected list"
        )
    if not isinstance(samples, list):
        raise TypeError(
            f"{path} data field is {type(samples).__name__}, expected list"
        )

    return results, [normalize_sample(sample) for sample in samples], payload


def normalize_sample(sample: Any) -> dict[str, Any]:
    if isinstance(sample, dict):
        normalized = dict(sample)
        judge_input = normalized.get("judge_input")
        if isinstance(judge_input, list | tuple):
            question, correct_answer, model_answer, judge_note = (
                unpack_judge_input(judge_input)
            )
            normalized.setdefault("judge_question", question)
            normalized.setdefault("judge_correct_answer", correct_answer)
            normalized.setdefault("model_answer", model_answer)
            normalized.setdefault("judge_note", judge_note)
            normalized.setdefault("question", question)
            normalized.setdefault("answer", correct_answer)
        return normalized

    if isinstance(sample, list | tuple):
        question, correct_answer, model_answer, judge_note = unpack_judge_input(
            sample
        )
        return {
            "judge_input": list(sample),
            "judge_question": question,
            "judge_correct_answer": correct_answer,
            "model_answer": model_answer,
            "judge_note": judge_note,
            "question": question,
            "answer": correct_answer,
        }

    return {"value": sample}


def unpack_judge_input(
    judge_input: list[Any] | tuple[Any, ...],
) -> tuple[str, str, str, str]:
    values = [str(value) for value in judge_input[:4]]
    values.extend([""] * (4 - len(values)))
    question, correct_answer, model_answer, judge_note = values[:4]
    return question, correct_answer, model_answer, judge_note


def sample_at(samples: list[dict[str, Any]], index: int) -> dict[str, Any]:
    if index >= len(samples):
        return {}
    return samples[index]


def pct(value: int, total: int) -> str:
    if total == 0:
        return "0.00%"
    return f"{value / total:.2%}"


def result_is_correct(value: Any) -> bool:
    return value == 1


def attempt_is_exact_match(attempt: dict[str, Any]) -> bool:
    return attempt.get("greedy_label") == "em"


def exact_match_attempt_count(sample: dict[str, Any]) -> int:
    attempts = sample.get("attempts")
    if isinstance(attempts, list):
        return sum(
            1
            for attempt in attempts
            if isinstance(attempt, dict) and attempt_is_exact_match(attempt)
        )

    return int(sample.get("greedy_label") == "em")


def exact_match_results(data: list[dict[str, Any]]) -> list[int]:
    return [int(exact_match_attempt_count(sample) > 0) for sample in data]


def representative_attempt(
    sample: dict[str, Any], exact_match: bool
) -> dict[str, Any]:
    attempts = sample.get("attempts")
    if isinstance(attempts, list):
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            if attempt_is_exact_match(attempt) == exact_match:
                return attempt

    return sample


def attempt_count(sample: dict[str, Any]) -> int:
    attempts = sample.get("attempts")
    if isinstance(attempts, list):
        return len(attempts)
    return int("result" in sample)


def question_count(sample: dict[str, Any]) -> int:
    questions = sample.get("questions")
    if isinstance(questions, list):
        return len(questions)
    return int("question" in sample)


def has_multiple_questions(
    payload: dict[str, Any], data: list[dict[str, Any]]
) -> bool:
    questions_per_sample = payload.get("questions_per_sample")
    if isinstance(questions_per_sample, int) and questions_per_sample > 1:
        return True

    return any(question_count(sample) > 1 for sample in data)


def max_attempt_count(data: list[dict[str, Any]]) -> int:
    return max((attempt_count(sample) for sample in data), default=0)


def max_question_count(data: list[dict[str, Any]]) -> int:
    return max((question_count(sample) for sample in data), default=0)


def mtfkp_k(payload: dict[str, Any], data: list[dict[str, Any]]) -> int:
    samples_per_question = payload.get("samples_per_question")
    if isinstance(samples_per_question, int) and samples_per_question > 0:
        if samples_per_question == 1 and has_multiple_questions(payload, data):
            questions_per_sample = payload.get("questions_per_sample")
            if (
                isinstance(questions_per_sample, int)
                and questions_per_sample > 1
            ):
                return questions_per_sample
            return max(max_attempt_count(data), max_question_count(data))
        return samples_per_question

    return max_attempt_count(data)
