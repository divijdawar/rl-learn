"""Dataset loading and prompt preparation for Open-RS Experiment 1."""

from __future__ import annotations

from datasets import Dataset, load_dataset


DATASET_ID = "knoveleng/open-s1"

SYSTEM_PROMPT = """A conversation between User and Assistant. The user asks a
mathematics question, and the Assistant solves it. First provide the reasoning
inside <think> and </think> tags. Then provide the final response inside
<answer> and </answer> tags, with the final answer written as \\boxed{...}.
Respond in English only."""

REQUIRED_COLUMNS = {"problem", "answer"}


def _build_prompt(example: dict[str, object]) -> dict[str, object]:
    problem = str(example["problem"]).strip()
    answer = str(example["answer"]).strip()

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        "answer": answer,
    }


def load_training_dataset(
    dataset_id: str = DATASET_ID,
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
) -> Dataset:
    """Load open-s1 and return leakage-free prompts with reference answers."""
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


__all__ = ["DATASET_ID", "SYSTEM_PROMPT", "load_training_dataset"]
