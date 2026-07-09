"""Dataset loading and prompt preparation for Open-RS Experiment 1."""

from __future__ import annotations

import re
from datasets import Dataset, load_dataset


DATASET_ID = "knoveleng/open-rs"

SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, "
    "and the Assistant solves it. The assistant first thinks about the reasoning "
    "process in the mind and then provides the user with the answer, and put "
    "your final answer within \\boxed{}. The reasoning process and answer "
    "are enclosed within <think> </think> and <answer> </answer> tags, "
    "respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>. Note that respond by English, "
    "NOT use other languages."
)

REQUIRED_COLUMNS = {"problem", "answer"}

_BOXED_RE = re.compile(r"\\boxed\{.*\}", re.DOTALL)


def _wrap_boxed(answer: str) -> str:
    """Wrap answer in \\boxed{...} if it isn't already."""
    if _BOXED_RE.search(answer):
        return answer
    return f"\\boxed{{{answer}}}"


def _build_prompt(example: dict[str, object]) -> dict[str, object]:
    problem = str(example["problem"])
    answer = str(example["answer"])

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        "answer": _wrap_boxed(answer),
    }


def load_training_dataset(
    dataset_id: str = DATASET_ID,
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
) -> Dataset:
    dataset = load_dataset(dataset_id, split=split)

    missing_columns = REQUIRED_COLUMNS.difference(dataset.column_names)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    dataset = dataset.filter(
        lambda example: bool(str(example["problem"]).strip())
        and bool(str(example["answer"]).strip()),
        desc="Removing empty problems and answers",
    )
    dataset = dataset.map(
        _build_prompt,
        remove_columns=dataset.column_names,
        desc="Building GRPO prompts",
    )

    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        sample_count = min(max_samples, len(dataset))
        dataset = dataset.shuffle(seed=seed).select(range(sample_count))

    return dataset

