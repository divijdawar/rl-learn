from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Optional


_FORMAT_PATTERN = re.compile(
    r"^\s*<think>\s*.+?\s*</think>\s*"
    r"<answer>\s*.+?\s*</answer>\s*$",
    flags=re.DOTALL,
)


def _completion_text(completion: Any) -> str:
    """Extract text from either a standard or conversational completion."""
    if isinstance(completion, str):
        return completion

    if isinstance(completion, dict):
        return str(completion.get("content", ""))

    if isinstance(completion, Sequence) and completion:
        last_message = completion[-1]
        if isinstance(last_message, dict):
            return str(last_message.get("content", ""))

    return ""


def format_reward(
    completions: list[Any],
    **_: Any,
) -> list[float]:
    contents = [_completion_text(c) for c in completions]
    return [1.0 if _FORMAT_PATTERN.fullmatch(content) else 0.0 for content in contents]


def accuracy_reward(
    completions: list[Any],
    solution: list[str] | None = None,
    answer: list[str] | None = None,
    **_: Any,
) -> list[Optional[float]]:

    from latex2sympy2_extended import NormalizationConfig
    from math_verify import LatexExtractionConfig, parse, verify

    references = solution if solution is not None else answer
    if references is None:
        raise ValueError("accuracy_reward requires a 'solution' or 'answer' column")
    if len(completions) != len(references):
        raise ValueError("completions and reference answers must have equal lengths")

    answer_extraction = [
        LatexExtractionConfig(
            normalization_config=NormalizationConfig(
                nits=False,
                malformed_operators=False,
                basic_latex=True,
                equations=True,
                boxed="all",
                units=True,
            ),
            boxed_match_priority=0,
            try_extract_without_anchor=False,
        )
    ]

    contents = [_completion_text(c) for c in completions]
    rewards: list[Optional[float]] = []
    for content, sol in zip(contents, references, strict=True):
        gold_parsed = parse(sol, extraction_mode="first_match")
        if len(gold_parsed) != 0:
            answer_parsed = parse(
                content,
                extraction_config=answer_extraction,
                extraction_mode="first_match",
            )
            try:
                reward: Optional[float] = float(verify(gold_parsed, answer_parsed))
            except Exception as e:
                print(f"verify failed: {e}, answer: {answer_parsed}, gold: {gold_parsed}")
                reward = None
        else:
            reward = None
            print("Failed to parse gold solution: ", sol)
        rewards.append(reward)

    return rewards
