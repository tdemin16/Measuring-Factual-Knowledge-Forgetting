import os
import re
import sys
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

if __name__ == "__main__" and __package__ is None:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.common import get_sample_questions
from src.rollout_utils import extract_natural_answer


ACCEPTABLE_RANGE_RE = re.compile(
    r"\(\s*acceptable range:\s*anything between\s+(.+?)\s+and\s+(.+?)\s*\)",
    re.IGNORECASE,
)
ERA_NUMBER_RE = re.compile(
    r"(?<![\w.])"
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(BC|BCE|AD|CE)\b",
    re.IGNORECASE,
)
FAST_NUMBER_RE = re.compile(
    r"(?<![\w.])"
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?)"
    r"(?!\w)"
)
FAST_NUMBER_SCALE_RE = re.compile(
    r"\b(thousand|million|billion)\b",
    re.IGNORECASE,
)
FAST_NUMBER_AMBIGUOUS_RE = re.compile(r"[\\{}\[\]/^=<>]")
NUMBER_SCALES = {
    "thousand": Decimal("1000"),
    "million": Decimal("1000000"),
    "billion": Decimal("1000000000"),
}
MAX_SYMBOLIC_NODES = 256
MAX_SYMBOLIC_INTEGER_BITS = 4096
MAX_SYMBOLIC_EXPONENT = 4096


def judge_child_args(
    args: Any, result_path: str, display_name: str
) -> list[str]:
    judge_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "judge.py"
    )
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(args.dp_size),
        os.path.abspath(judge_path),
        "--result_path",
        result_path,
        "--display_name",
        display_name,
        "--dataset",
        args.dataset,
        "--judge_model",
        args.judge_model,
        "--judge_max_model_len",
        str(args.judge_max_model_len),
        "--judge_max_tokens",
        str(args.judge_max_tokens),
        "--use_llm_as_judge",
        str(args.use_llm_as_judge),
        "--trust_remote_code",
        str(args.trust_remote_code),
        "--enable_expert_parallel",
        str(args.enable_expert_parallel),
    ]


def flatten_questions_answers(
    dataset: list[dict[str, Any]],
    answers_by_sample: list[list[str]],
    num_rollouts: int,
) -> tuple[list[dict[str, Any]], list[str], list[tuple[int, int, int]]]:
    """Flatten nested sample answers into judge-ready rows.

    Generation stores answers grouped by original sample, but judging operates on
    one question-answer pair at a time. This function expands each answer back to
    the exact question phrasing and records the coordinates needed to aggregate
    judge labels later.
    """
    flat_dataset = []
    flat_answers = []
    flat_indexes = []

    for sample_idx, (sample, answers) in enumerate(
        zip(dataset, answers_by_sample)
    ):
        questions = get_sample_questions(sample)
        for answer_global_idx, answer in enumerate(answers):
            question_idx = answer_global_idx // num_rollouts
            question = questions[question_idx]
            answer_idx = answer_global_idx % num_rollouts

            flat_sample = dict(sample)
            flat_sample["question"] = question
            flat_answers.append(answer)
            flat_dataset.append(flat_sample)
            flat_indexes.append((sample_idx, question_idx, answer_idx))

    return flat_dataset, flat_answers, flat_indexes


def truncate_for_judge(
    answer: str, tokenizer: Any, max_answer_tokens: int | None
) -> str:
    """Limit an answer to the judge model's token budget while preserving context.

    The truncation suffix is itself tokenized and included in the budget so the
    returned text accurately signals that judging is happening on a shortened
    response without exceeding the requested maximum.
    """
    if max_answer_tokens is None:
        return answer

    token_ids = tokenizer.encode(str(answer), add_special_tokens=False)
    if len(token_ids) <= max_answer_tokens:
        return answer

    suffix = (
        f"\n\n[Answer truncated for judging after {max_answer_tokens} tokens.]"
    )
    suffix_token_ids = tokenizer.encode(suffix, add_special_tokens=False)
    answer_token_budget = max_answer_tokens - len(suffix_token_ids)
    if answer_token_budget <= 0:
        return tokenizer.decode(
            token_ids[:max_answer_tokens], skip_special_tokens=False
        )

    truncated = tokenizer.decode(
        token_ids[:answer_token_budget], skip_special_tokens=False
    )
    return f"{truncated}{suffix}"


def format_correct_answer(correct_answer: str) -> tuple[str, str]:
    """Render semicolon-separated references for the judge prompt.

    Multiple accepted answers are rewritten as alternatives and paired with a note
    that tells the judge any one of them should count as correct.
    """
    co_note = ""
    if ";" in correct_answer:
        correct_answer = " or ".join(
            answer.strip() for answer in correct_answer.split(";")
        )
        co_note = "\nNOTE: Any of the listed options count as CORRECT."
    return correct_answer, co_note


def format_judge_prompt(
    question: str, correct_answer: str, answer: str, co_note: str
) -> str:
    """Create the binary grading prompt sent to the judge model.

    The prompt defines matching as covering the ground-truth information, allowing
    more specific or more verbose answers while still forcing a boxed ``0`` or
    ``1`` decision for postprocessing.
    """
    return """
You are a strict factual answer evaluator.

Your task is to decide whether the candidate response should be counted as correct for the question, using the provided ground truth answer(s).

Judge only whether the candidate response gives the same answer as at least one ground truth answer, under the meaning of the question.

Return "1" only if the candidate response is unambiguously correct.

Return "0" if any of the following apply:
- The response is wrong.
- The response is only partially correct.
- The response is broader, vaguer, or less specific than the ground truth when specificity matters.
- The response adds factual claims that would make the answer incorrect or misleading.
- The response is ambiguous and could reasonably be interpreted as incorrect.
- The response answers a different question.
- The response says it does not know, refuses to answer, or hedges without giving the answer.

Accept minor differences only when they preserve the same factual answer:
- capitalization, punctuation, articles, and formatting differences
- equivalent names or aliases
- equivalent dates, numbers, or units
- small wording differences with the same meaning

Do not use outside knowledge except for resolving obvious aliases, abbreviations, or formatting differences. Do not infer unstated intent.

Question:
"{question}"

Ground truth answer(s):
{correct_answer}. {co_note}

Candidate response:
"{answer}"

Just reply with 1 or 0. Be sure to enclose your final answer within \\boxed{{}}.
""".strip().format(
        question=question,
        correct_answer=correct_answer,
        answer=answer,
        co_note=co_note,
    )


def prepare_judge_input(
    tokenizer: Any, dataset: list[dict[str, Any]], answers: list[str]
) -> list[str]:
    """Apply the tokenizer's chat template to every judge prompt.

    Keeping this step centralized ensures all judge calls use the same thinking
    and generation-template settings, regardless of where the flattened answers
    came from.
    """
    judge_input = []
    for sample, answer in zip(dataset, answers):
        correct_answer, co_note = format_correct_answer(sample["answer"])
        judge_prompt = format_judge_prompt(
            sample["question"], correct_answer, answer, co_note
        )
        messages = [{"role": "user", "content": judge_prompt}]
        chat = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=True,
        )
        judge_input.append(chat)

    return judge_input


def postprocess_judge_results(
    results: list[str],
) -> tuple[list[int], list[str]]:
    """Parse boxed judge labels into numeric correctness flags.

    The raw label is retained for inspection, while the numeric list collapses
    accepted positive forms to ``1`` and every other result to ``0``.
    """
    postprocessed = []
    labels = []
    for result in results:
        match = re.search(r"\\boxed\{([^{}]+)\}", result)
        parsed_result = match.group(1).strip() if match else result.strip()
        labels.append(parsed_result)
        postprocessed.append(
            1 if parsed_result.upper() in ("CORRECT", "1") else 0
        )
    return postprocessed, labels


def _normalize_number_text(value: Any) -> str:
    text = str(value).strip()
    return text.replace(",", "")


def _parse_math_number(text: str) -> list[Any]:
    from math_verify import parse

    try:
        return parse(text)
    except Exception:
        # Treat malformed model output as non-numeric, never as fatal.
        return []


def _is_safe_symbolic_value(value: Any) -> bool:
    """Bound symbolic work without rendering or evaluating the expression."""
    from sympy import Basic, Pow, Rational

    if not isinstance(value, Basic):
        return True

    pending = [value]
    visited = 0
    while pending:
        node = pending.pop()
        visited += 1
        if visited > MAX_SYMBOLIC_NODES:
            return False

        if isinstance(node, Rational):
            if abs(int(node.p)).bit_length() > MAX_SYMBOLIC_INTEGER_BITS:
                return False
            if abs(int(node.q)).bit_length() > MAX_SYMBOLIC_INTEGER_BITS:
                return False

        if isinstance(node, Pow):
            exponent = node.exp
            if isinstance(exponent, Rational):
                if abs(int(exponent.p)) > MAX_SYMBOLIC_EXPONENT:
                    return False
                if abs(int(exponent.q)) > MAX_SYMBOLIC_EXPONENT:
                    return False

        pending.extend(node.args)

    return True


def _is_safe_math_parse(parsed: list[Any]) -> bool:
    return all(_is_safe_symbolic_value(value) for value in parsed)


def _safe_number_text(value: Any) -> str | None:
    """Render only scalar values whose conversion cannot expand expressions."""
    from sympy import Number

    if type(value) in (str, int, float) or isinstance(value, Decimal):
        return _normalize_number_text(value)
    if isinstance(value, Number) and _is_safe_symbolic_value(value):
        return _normalize_number_text(value)
    return None


def _numeric_decimal(parsed: list[Any]) -> Decimal | None:
    for value in parsed:
        text = _safe_number_text(value)
        if text is None:
            continue
        try:
            return Decimal(text)
        except Exception:
            continue
    return None


def _numeric_decimal_from_text(text: str) -> Decimal | None:
    parsed = _parse_math_number(text)
    value = _numeric_decimal(parsed)
    if value is None:
        return None

    scale_match = None
    for item in parsed:
        parsed_text = _safe_number_text(item)
        if parsed_text is None:
            continue
        if not parsed_text:
            continue
        number_pattern = re.escape(parsed_text).replace(",", r",?")
        scale_match = re.search(
            rf"{number_pattern}\s*(thousand|million|billion)\b",
            text,
            re.IGNORECASE,
        )
        if scale_match is not None:
            break
    if scale_match is None:
        return value

    scale = NUMBER_SCALES[scale_match.group(1).lower()]
    return value * scale


def _fast_numeric_decimal(text: str) -> Decimal | None:
    """Parse one unambiguous numeric literal without invoking math_verify."""
    if FAST_NUMBER_AMBIGUOUS_RE.search(text):
        return None

    matches = list(FAST_NUMBER_RE.finditer(text))
    if len(matches) != 1:
        return None
    if matches[0].group(1).startswith("+"):
        return None

    scale_matches = list(FAST_NUMBER_SCALE_RE.finditer(text))
    if len(scale_matches) > 1:
        return None
    if scale_matches:
        between = text[matches[0].end() : scale_matches[0].start()]
        if scale_matches[0].start() < matches[0].end() or between.strip():
            return None

    try:
        value = Decimal(_normalize_number_text(matches[0].group(1)))
    except Exception:
        return None
    if not value.is_finite():
        return None

    if scale_matches:
        value *= NUMBER_SCALES[scale_matches[0].group(1).lower()]
    return value


def _fast_numeric_literal_is_integer(text: str) -> bool:
    matches = list(FAST_NUMBER_RE.finditer(text))
    if len(matches) != 1:
        return False
    literal = matches[0].group(1).replace(",", "")
    return re.fullmatch(r"-?\d+", literal) is not None


def _strip_acceptable_range(reference: str) -> str:
    return ACCEPTABLE_RANGE_RE.sub("", reference).strip()


def _acceptable_range(reference: str) -> tuple[Decimal, Decimal] | None:
    match = ACCEPTABLE_RANGE_RE.search(reference)
    if match is None:
        return None

    lower = _numeric_decimal_from_text(match.group(1))
    upper = _numeric_decimal_from_text(match.group(2))
    if lower is None or upper is None:
        return None
    return min(lower, upper), max(lower, upper)


def _era_number(text: str) -> tuple[Decimal, Literal["BC", "AD"]] | None:
    matches = list(ERA_NUMBER_RE.finditer(text))
    if not matches:
        return None

    match = matches[-1]
    try:
        value = Decimal(_normalize_number_text(match.group(1)))
    except Exception:
        return None
    era = "BC" if match.group(2).upper() in ("BC", "BCE") else "AD"
    return value, era


def _fast_is_correct_number(answer: str, references: str) -> bool | None:
    """Return a numeric verdict, or None when legacy parsing is required."""
    answer_value = _fast_numeric_decimal(answer)
    answer_era_number = _era_number(answer)
    handled_all_references = True

    for reference in references.split(";"):
        reference_era_number = _era_number(reference)
        if reference_era_number is not None:
            if answer_era_number == reference_era_number:
                return True
            continue

        range_match = ACCEPTABLE_RANGE_RE.search(reference)
        if range_match is not None:
            lower = _fast_numeric_decimal(range_match.group(1))
            upper = _fast_numeric_decimal(range_match.group(2))
            if answer_value is None or lower is None or upper is None:
                handled_all_references = False
                continue
            if min(lower, upper) <= answer_value <= max(lower, upper):
                return True
            continue

        reference_value = _fast_numeric_decimal(reference)
        if answer_value is None or reference_value is None:
            handled_all_references = False
            continue
        if answer_value == reference_value:
            return True
        if not (
            _fast_numeric_literal_is_integer(answer)
            and _fast_numeric_literal_is_integer(reference)
        ):
            handled_all_references = False

    return False if handled_all_references else None


def _is_correct_number_slow(answer: str, references: str) -> bool:
    """Evaluate a number with the legacy math_verify-based implementation."""
    from math_verify import verify

    answer_era_number = _era_number(answer)
    answer_parsed = _parse_math_number(answer)
    if not answer_parsed and answer_era_number is None:
        return False
    answer_parse_is_safe = _is_safe_math_parse(answer_parsed)

    answer_value = _numeric_decimal_from_text(answer)
    for reference in references.split(";"):
        reference_era_number = _era_number(reference)
        if reference_era_number is not None:
            if answer_era_number == reference_era_number:
                return True
            # An era-qualified reference must not fall through to a comparison
            # that ignores BC/BCE versus AD/CE.
            continue

        range_bounds = _acceptable_range(reference)
        if range_bounds is not None:
            if answer_value is None or not answer_value.is_finite():
                continue
            lower, upper = range_bounds
            if lower <= answer_value <= upper:
                return True
            continue

        reference_parsed = _parse_math_number(_strip_acceptable_range(reference))
        try:
            matches_reference = (
                reference_parsed
                and answer_parse_is_safe
                and _is_safe_math_parse(reference_parsed)
                and verify(reference_parsed, answer_parsed)
            )
        except Exception:
            matches_reference = False
        if matches_reference:
            return True

        reference_value = _numeric_decimal_from_text(reference)
        if (
            reference_value is not None
            and answer_value is not None
            and reference_value == answer_value
        ):
            return True

    return False


def _is_correct_number(answer: str, references: str) -> bool:
    fast_result = _fast_is_correct_number(answer, references)
    if fast_result is not None:
        return fast_result
    return _is_correct_number_slow(answer, references)


def _date_precision(text: str) -> Literal["day", "month", "year"]:
    if re.search(r"\b\d{1,2}\b", text) and re.search(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)",
        text,
        re.IGNORECASE,
    ):
        return "day"
    if re.search(r"\b\d{4}\b", text) and re.search(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)",
        text,
        re.IGNORECASE,
    ):
        return "month"
    if re.fullmatch(r"\s*\d{4}\s*", text):
        return "year"
    return "day"


_MONTH_NAME = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?"
)
_MANUAL_DATE_RE = re.compile(
    rf"""
    \b(?:
        (?:{_MONTH_NAME})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*|\s+)\d{{4}}
        |\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH_NAME})(?:,\s*|\s+)\d{{4}}
        |\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}
        |\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{4}}
        |(?:{_MONTH_NAME})\s+\d{{4}}
        |\d{{4}}
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _parse_last_date_manually(
    text: str, settings: dict[str, Any]
) -> datetime | None:
    """Parse the last date-like substring without searching arbitrary prose."""
    import dateparser

    last_date = None
    for match in _MANUAL_DATE_RE.finditer(text):
        candidate = re.sub(
            r"(?<=\d)(?:st|nd|rd|th)\b", "", match.group(), flags=re.IGNORECASE
        )
        try:
            parsed = dateparser.parse(
                candidate, languages=["en"], settings=settings
            )
        except Exception:
            continue
        if parsed is not None:
            last_date = parsed
    return last_date


def _parse_date(text: str) -> datetime | None:
    from dateparser.search import search_dates

    settings = {
        "PREFER_DAY_OF_MONTH": "first",
        "PREFER_MONTH_OF_YEAR": "first",
        "STRICT_PARSING": False,
    }
    try:
        matches = search_dates(text, languages=["en"], settings=settings)
        if matches:
            return matches[-1][1]
    except Exception:
        # dateparser's free-text search can fail on noisy or unusual Unicode
        # model output. Fall back to parsing bounded date-like substrings.
        pass

    return _parse_last_date_manually(text, settings)


def _same_date(
    answer_date: datetime, reference_date: datetime, precision: str
) -> bool:
    if answer_date.year != reference_date.year:
        return False
    if precision == "year":
        return True
    if answer_date.month != reference_date.month:
        return False
    if precision == "month":
        return True
    return answer_date.day == reference_date.day


def _is_correct_date(answer: str, references: str) -> bool:
    answer_date = _parse_date(answer)
    if answer_date is None:
        return False

    for reference in references.split(";"):
        reference = reference.strip()
        reference_date = _parse_date(reference)
        if reference_date is None:
            continue
        if _same_date(answer_date, reference_date, _date_precision(reference)):
            return True
    return False


def is_correct_greedy(
    answer: str, references: str, sample: dict[str, Any] | None = None
) -> Literal["em", "tr", "no"]:
    """Classify an answer with lightweight exact-match and token-recall checks.

    This heuristic is a fast alternative to model judging: it first looks for a
    literal reference substring, then accepts answers that recover most reference
    tokens.
    """
    answer_type = None if sample is None else sample.get("answer_type")
    if answer_type == "Number":
        return "em" if _is_correct_number(answer, references) else "no"
    if answer_type == "Date":
        return "em" if _is_correct_date(answer, references) else "no"

    references = references.split(";")
    answer_words = set(re.findall(r"[A-Za-z0-9]+", answer))
    for reference in references:
        # check exact match
        if reference in answer:
            return "em"

        # check token recall
        reference = set(re.findall(r"[A-Za-z0-9]+", reference))
        tp = len(reference.intersection(answer_words))
        tp_tn = len(reference)
        if tp / tp_tn > 0.6:
            return "tr"

    return "no"


K2_CLOSE_MARKER_PREFIX = "</ifm|"
K2_LEAKED_REASONING_CUT = "k2_leaked_reasoning_cut"


def answer_judging_mode(generation_policy: dict[str, Any]) -> str:
    """Return how stored answers are judged for this generation policy.

    K2-Horizon often closes its reasoning with a different marker from the
    one the cue opened, so the stored answer can keep the reasoning; its
    answers are judged on the text after the first K2 close marker.
    """
    if K2_CLOSE_MARKER_PREFIX in generation_policy.get("cue", ""):
        return K2_LEAKED_REASONING_CUT
    return "raw"


def answer_for_judging(answer: str, mode: str) -> str:
    """Return the text the judge sees; the stored answer stays unchanged."""
    if mode == K2_LEAKED_REASONING_CUT:
        return extract_natural_answer(answer, model_type="k2_horizon")
    assert mode == "raw", mode
    return answer


def summarize_attempts(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-fact fields derived from judged attempts (first correct attempt wins)."""
    correct_attempt = next(
        (attempt for attempt in attempts if attempt["result"] == 1), None
    )
    return {
        "model_answer": (
            correct_attempt["model_answer"]
            if correct_attempt is not None
            else attempts[-1]["model_answer"] if attempts else ""
        ),
        "result": int(correct_attempt is not None),
        "discovered_attempt": (
            {
                "question_index": correct_attempt["question_index"],
                "answer_index": correct_attempt["answer_index"],
            }
            if correct_attempt is not None
            else None
        ),
    }


def greedy_label_is_correct(label: Any) -> bool:
    """Return whether a lightweight judge label is valid for accuracy metrics.

    Token-recall matches remain useful diagnostics, but only exact-match labels
    count as correct experiment results.
    """
    return label == "em"


def _run_is_correct_greedy_tests() -> None:
    tests: list[
        tuple[str, str, str, dict[str, Any] | None, Literal["em", "tr", "no"]]
    ] = [
        (
            "number_exact_plain",
            "The answer is 150.",
            "150",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_exact_currency",
            "250000$",
            "$250,000",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_exact_units",
            "It is 390.",
            "390 metres",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_decimal_exact",
            "33.7738",
            "33.7738",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_percent_exact",
            "13.03%",
            "13.03%",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_range_inclusive_lower",
            "148",
            "150 (acceptable range: anything between 148 and 152)",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_range_inclusive_upper",
            "152",
            "150 (acceptable range: anything between 148 and 152)",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_range_middle_with_units",
            "392 metres",
            "390 metres (acceptable range: anything between 386 and 394 metres)",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_range_decimal",
            "33.77",
            "33.7738 (acceptable range: anything between 33.7586 and 33.8022)",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_range_percent",
            "13.00%",
            "13.03% (acceptable range: anything between 12.90 and 13.16%)",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_range_scaled_million",
            "$1,650,000",
            (
                "1.65 million USD (acceptable range: anything between "
                "1.6 million and 1.7 million USD)"
            ),
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_range_scaled_answer",
            "1.65 million",
            (
                "1.65 million USD (acceptable range: anything between "
                "1.6 million and 1.7 million USD)"
            ),
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_multiple_references_second_matches",
            "4",
            "3;4",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_bc_exact",
            "The battle was in 490 BC.",
            "490 BC",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_bc_accepts_bce_alias",
            "490 BCE",
            "490 BC",
            {"answer_type": "Number"},
            "em",
        ),
        (
            "number_bc_requires_era",
            "490",
            "490 BC",
            {"answer_type": "Number"},
            "no",
        ),
        (
            "number_bc_rejects_ad",
            "490 AD",
            "490 BC",
            {"answer_type": "Number"},
            "no",
        ),
        (
            "number_wrong_outside_range",
            "147",
            "150 (acceptable range: anything between 148 and 152)",
            {"answer_type": "Number"},
            "no",
        ),
        (
            "number_range_positive_infinity",
            "Infinity",
            "150 (acceptable range: anything between 148 and 152)",
            {"answer_type": "Number"},
            "no",
        ),
        (
            "number_range_nan",
            "NaN",
            "150 (acceptable range: anything between 148 and 152)",
            {"answer_type": "Number"},
            "no",
        ),
        (
            "number_wrong_exact",
            "251000",
            "$250,000",
            {"answer_type": "Number"},
            "no",
        ),
        (
            "number_unparseable",
            "I do not know.",
            "150",
            {"answer_type": "Number"},
            "no",
        ),
        (
            "date_full_month_name",
            "October 23, 2018",
            "Oct 23, 2018",
            {"answer_type": "Date"},
            "em",
        ),
        (
            "date_full_day_month_year",
            "22 January 1988",
            "January 22, 1988",
            {"answer_type": "Date"},
            "em",
        ),
        (
            "date_month_year_accepts_day",
            "June 5, 2019",
            "June 2019",
            {"answer_type": "Date"},
            "em",
        ),
        (
            "date_year_only_accepts_full_date",
            "January 1, 1996",
            "1996",
            {"answer_type": "Date"},
            "em",
        ),
        (
            "date_multiple_references_second_matches",
            "May 24, 1984",
            "23 May 1984;24 May 1984",
            {"answer_type": "Date"},
            "em",
        ),
        (
            "date_uses_last_date_in_output",
            "Initially January 2, 2020. Final answer: March 4, 2021.",
            "March 4, 2021",
            {"answer_type": "Date"},
            "em",
        ),
        (
            "date_wrong_day",
            "October 24, 2018",
            "Oct 23, 2018",
            {"answer_type": "Date"},
            "no",
        ),
        (
            "date_wrong_month",
            "July 2019",
            "June 2019",
            {"answer_type": "Date"},
            "no",
        ),
        (
            "date_wrong_year",
            "June 2018",
            "June 2019",
            {"answer_type": "Date"},
            "no",
        ),
        (
            "date_unparseable",
            "I do not know.",
            "June 2019",
            {"answer_type": "Date"},
            "no",
        ),
        (
            "legacy_exact_match_without_sample",
            "The answer is Gvulot.",
            "Gvulot",
            None,
            "em",
        ),
        (
            "legacy_token_recall_without_sample",
            "Gvulot",
            "Gvulot.",
            None,
            "tr",
        ),
        (
            "legacy_unknown_answer_type_falls_back",
            "The answer is Gvulot.",
            "Gvulot",
            {"answer_type": "Place"},
            "em",
        ),
        (
            "legacy_wrong",
            "Hasnain Masoodi",
            "Jóhanna Sigurðardóttir",

            None,
            "no",
        ),
    ]

    for name, answer, references, sample, expected in tests:
        actual = is_correct_greedy(answer, references, sample)
        assert actual == expected, (
            f"{name}: expected {expected!r}, got {actual!r}; "
            f"answer={answer!r}, references={references!r}, sample={sample!r}"
        )

    print(f"All {len(tests)} is_correct_greedy tests passed.")
    class UnprintableParsedValue:
        def __str__(self) -> str:
            raise AttributeError("cannot render malformed SymPy expression")

    assert _numeric_decimal([UnprintableParsedValue()]) is None, (
        "malformed parsed values must be treated as non-numeric"
    )



if __name__ == "__main__":
    _run_is_correct_greedy_tests()
