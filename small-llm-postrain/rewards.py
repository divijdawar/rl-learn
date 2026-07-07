from __future__ import annotations
import re
from collections.abc import Sequence
from typing import Any

from math_verify import LatexExtractionConfig, parse, verify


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


def format_reward(completions: list[Any], **_: Any) -> list[float]:
    """Reward completions containing one complete think/answer structure."""
    return [
        1.0 if _FORMAT_PATTERN.fullmatch(_completion_text(completion)) else 0.0
        for completion in completions
    ]


def accuracy_reward(
    completions: list[Any],
    solution: list[str] | None = None,
    answer: list[str] | None = None,
    **_: Any,
) -> list[float]:
    """Verify each completion's boxed answer against its reference solution."""
    references = solution if solution is not None else answer
    if references is None:
        raise ValueError("accuracy_reward requires a 'solution' or 'answer' column")
    if len(completions) != len(references):
        raise ValueError("completions and reference answers must have equal lengths")

    rewards: list[float] = []
    extraction = [LatexExtractionConfig()]

    for completion, reference in zip(completions, references, strict=True):
        try:
            gold = parse(
                str(reference),
                extraction_config=extraction,
                extraction_mode="first_match",
            )
            predicted = parse(
                _completion_text(completion),
                extraction_config=extraction,
                extraction_mode="first_match",
            )
            rewards.append(float(bool(gold) and bool(verify(predicted, gold))))
        except Exception:
            # A malformed model response should receive no reward, not stop training.
            rewards.append(0.0)

    return rewards


__all__ = ["accuracy_reward", "format_reward"]
