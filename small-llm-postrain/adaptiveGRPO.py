"""Adaptive group-size GRPO: per-prompt rollout expansion based on reward variance.

TRL's stock GRPOTrainer assumes a fixed group size (``num_generations``). True
adaptive groups are ragged, so the trainer must carry a ``group_id`` per
completion and compute advantages by group_id. The pure helpers below are
version-independent; the TRL-specific overrides live in ``AdaptiveGRPOTrainer``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from trl import GRPOTrainer


@dataclass(frozen=True)
class AdaptiveGroupConfig:
    """Controls per-prompt adaptive completion allocation."""

    initial_completions: int = 2
    completion_increment: int = 2
    max_completions: int = 8
    reward_variance_threshold: float = 0.05
    tie_probe_completions: int = 4
    advantage_eps: float = 1e-4


class GroupDecision(NamedTuple):
    """Decision returned after scoring the current completions for one prompt."""

    needs_more: bool
    next_k: int
    reward_std: float
    reason: str


def should_expand_group(
    rewards: list[float],
    config: AdaptiveGroupConfig = AdaptiveGroupConfig(),
) -> GroupDecision:
    """Decide whether a prompt needs more completions.

    Policy:
    - Max cap: stop at ``max_completions``.
    - Below initial: sample up to ``initial_completions`` regardless of variance.
    - High reward variance: the prompt has useful disagreement; sample more.
    - Zero variance below ``tie_probe_completions``: the tie may be accidental;
      probe up to ``tie_probe_completions``.
    - Otherwise: stop and train on the current group.
    """
    k = len(rewards)
    mean = sum(rewards) / k
    var = sum((r - mean) ** 2 for r in rewards) / k
    std = var**0.5

    if k >= config.max_completions:
        return GroupDecision(False, k, std, "max_reached")
    if k < config.initial_completions:
        return GroupDecision(True, min(k + config.completion_increment, config.max_completions), std, "below_initial")
    if var >= config.reward_variance_threshold:
        return GroupDecision(True, min(k + config.completion_increment, config.max_completions), std, "high_variance")
    if std == 0.0 and k < config.tie_probe_completions:
        return GroupDecision(True, min(config.tie_probe_completions, config.max_completions), std, "tie_probe")
    return GroupDecision(False, k, std, "resolved")


def build_group_ids(group_sizes: list[int], device: torch.device | None = None) -> torch.Tensor:
    """Return one group_id per completion for ragged prompt groups.

    Example: ``[2, 6, 4] -> tensor([0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2])``.
    """
    if not group_sizes:
        raise ValueError("group_sizes must not be empty")
    return torch.repeat_interleave(
        torch.arange(len(group_sizes), device=device),
        torch.tensor(group_sizes, device=device),
    )


def grouped_advantages(
    rewards: torch.Tensor,
    group_ids: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Normalize rewards within each ragged prompt group.

    Replaces fixed-G logic like ``rewards.view(-1, num_generations)`` with
    explicit group IDs, supporting variable group sizes per prompt.
    """
    if rewards.numel() != group_ids.numel():
        raise ValueError("rewards and group_ids must have the same length")
    advantages = torch.zeros_like(rewards, dtype=torch.float32)
    for gid in torch.unique(group_ids):
        mask = group_ids == gid
        r = rewards[mask].float()
        if r.numel() > 1:
            advantages[mask] = (r - r.mean()) / (r.std(unbiased=False) + eps)
    return torch.nan_to_num(advantages)


class AdaptiveGRPOTrainer(GRPOTrainer):
    """GRPO trainer with per-prompt adaptive group sizes.

    Overrides two TRL-internal methods (version-sensitive — pin your TRL version):
      1. ``_generate_and_score_completions`` — generate in increments using
         ``should_expand_group``, attach ``group_ids`` to the batch.
      2. ``compute_loss`` — use ``grouped_advantages`` instead of the fixed
         ``rewards.view(-1, num_generations)`` reshape.

    The overrides below currently delegate to stock TRL (not yet adaptive).
    Implementing them requires TRL-version-specific code; see the TODOs.
    """

    def __init__(
        self,
        *args: Any,
        adaptive_group_config: AdaptiveGroupConfig | None = None,
        **kwargs: Any,
    ) -> None:
        self.adaptive_group_config = adaptive_group_config or AdaptiveGroupConfig()
        super().__init__(*args, **kwargs)

    def _generate_and_score_completions(self, inputs):
        # TODO: incremental generation loop using should_expand_group, build
        # group_ids, attach to the returned batch dict. Currently delegates to
        # stock TRL fixed-G behavior.
        return super()._generate_and_score_completions(inputs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # TODO: if "group_ids" in inputs, use grouped_advantages instead of
        # rewards.view(-1, num_generations). Currently delegates to stock TRL.
        return super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )