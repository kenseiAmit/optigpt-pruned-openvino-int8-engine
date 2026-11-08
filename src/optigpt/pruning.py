"""Layer-uniform structured attention-head pruning for GPT-2 transformers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import torch


@dataclass(frozen=True)
class PruningSummary:
    """Structured pruning accounting summary."""
    layers: int
    heads_per_layer_before: int
    heads_pruned_per_layer: int
    params_before: int
    params_after: int

    @property
    def params_removed(self) -> int:
        return self.params_before - self.params_after

    @property
    def reduction_pct(self) -> float:
        if self.params_before == 0:
            return 0.0
        return (self.params_removed / self.params_before) * 100.0


def count_parameters(model: torch.nn.Module) -> int:
    """Return total parameter count across all module tensors."""
    return sum(p.numel() for p in model.parameters())


def compute_head_prune_plan(n_layer: int, n_head: int, prune_fraction: float = 0.2) -> Dict[int, List[int]]:
    """Build a per-layer head-index pruning dictionary for transformers.prune_heads()."""
    if not 0.0 <= prune_fraction < 1.0:
        raise ValueError(f"prune_fraction must be in [0.0, 1.0), got {prune_fraction}")
    num_to_prune = int(n_head * prune_fraction)
    if num_to_prune == 0:
        return {}
    indices = list(range(num_to_prune))
    return {layer_idx: list(indices) for layer_idx in range(n_layer)}


def prune_attention_heads(
    model: torch.nn.Module,
    prune_fraction: float = 0.2,
    cast_fp16: bool = False,
) -> tuple[torch.nn.Module, PruningSummary]:
    """Prune `prune_fraction` of attention heads per transformer layer."""
    n_layer = int(model.config.n_layer)
    n_head = int(model.config.n_head)
    params_before = count_parameters(model)
    plan = compute_head_prune_plan(n_layer=n_layer, n_head=n_head, prune_fraction=prune_fraction)
    if plan:
        base = getattr(model, "base_model", model)
        base.prune_heads(plan)
    if cast_fp16:
        model = model.half()
    params_after = count_parameters(model)
    heads_pruned = len(next(iter(plan.values()))) if plan else 0
    return model, PruningSummary(
        layers=n_layer,
        heads_per_layer_before=n_head,
        heads_pruned_per_layer=heads_pruned,
        params_before=params_before,
        params_after=params_after,
    )
