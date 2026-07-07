"""Train Open-RS Experiment 1 with GRPO."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import set_seed
from trl import GRPOTrainer

from data import load_training_dataset
from grpo import MODEL_ID, SEED, training_config
from rewards import accuracy_reward, format_reward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce Open-RS Experiment 1 with GRPO."
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help="Trainer checkpoint directory from which to resume.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional deterministic dataset subset for smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    train_dataset = load_training_dataset(
        max_samples=args.max_samples,
        seed=SEED,
    )

    trainer = GRPOTrainer(
        model=MODEL_ID,
        args=training_config,
        train_dataset=train_dataset,
        # Keep this order synchronized with reward_weights=[1.0, 2.0].
        reward_funcs=[format_reward, accuracy_reward],
    )

    trainer.train(
        resume_from_checkpoint=(
            str(args.resume_from_checkpoint)
            if args.resume_from_checkpoint is not None
            else None
        )
    )
    trainer.save_model(training_config.output_dir)


if __name__ == "__main__":
    main()
