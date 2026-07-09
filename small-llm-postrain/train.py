"""Train Open-RS Experiment 1 with GRPO."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from transformers import set_seed
from trl import GRPOTrainer

from adaptiveGRPO import AdaptiveGRPOTrainer, AdaptiveGroupConfig
from data import load_training_dataset
from grpo import MODEL_ID, SEED, training_config
from rewards import accuracy_reward, format_reward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce Open-RS Experiment 1 with GRPO."
    )
    parser.add_argument(
        "--trainer",
        choices=("grpo", "adaptive-grpo"),
        default="grpo",
        help="Trainer implementation to run. adaptive-grpo is experimental.",
    )
    parser.add_argument(
        "--adaptive-initial-completions",
        type=int,
        default=2,
        help="Initial completions per prompt for adaptive-grpo.",
    )
    parser.add_argument(
        "--adaptive-completion-increment",
        type=int,
        default=2,
        help="Additional completions to sample when adaptive-grpo expands a group.",
    )
    parser.add_argument(
        "--adaptive-max-completions",
        type=int,
        default=8,
        help="Maximum completions per prompt for adaptive-grpo.",
    )
    parser.add_argument(
        "--adaptive-reward-variance-threshold",
        type=float,
        default=0.05,
        help=(
            "Reward variance threshold, not std threshold, that triggers more "
            "adaptive samples. For binary rewards at k=2, mixed rewards have "
            "variance 0.25."
        ),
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

    trainer_kwargs = {
        "model": MODEL_ID,
        "args": training_config,
        "train_dataset": train_dataset,
        # Keep this order synchronized with reward_weights=[1.0, 2.0].
        "reward_funcs": [format_reward, accuracy_reward],
    }

    if args.trainer == "adaptive-grpo":
        adaptive_config = copy.deepcopy(training_config)
        adaptive_config.num_generations = 1  # sampler: unique prompts; adaptive code expands
        trainer = AdaptiveGRPOTrainer(
            model=MODEL_ID,
            args=adaptive_config,
            train_dataset=train_dataset,
            reward_funcs=[format_reward, accuracy_reward],
            adaptive_group_config=AdaptiveGroupConfig(
                initial_completions=args.adaptive_initial_completions,
                completion_increment=args.adaptive_completion_increment,
                max_completions=args.adaptive_max_completions,
                reward_variance_threshold=args.adaptive_reward_variance_threshold,
            ),
        )
    else:
        trainer = GRPOTrainer(**trainer_kwargs)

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
