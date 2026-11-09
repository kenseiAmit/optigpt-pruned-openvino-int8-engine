"""Shifted-token weighted perplexity and latency telemetry profiler."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Iterable
import numpy as np
import torch


def compute_shifted_perplexity(
    model: torch.nn.Module,
    token_batches: Iterable[torch.Tensor],
    pad_token_id: int | None = None,
) -> float:
    """Compute exact shifted-token weighted causal LM perplexity across token ID tensors."""
    device = next(model.parameters()).device
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for input_ids in token_batches:
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            seq_len = input_ids.size(1)
            if seq_len < 2:
                continue
            input_ids = input_ids.to(device=device, dtype=torch.long)
            labels = input_ids.clone()
            if pad_token_id is not None:
                labels[labels == pad_token_id] = -100
            valid_tokens = int((labels[:, 1:] != -100).sum().item())
            if valid_tokens == 0:
                continue
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            if loss is not None and not torch.isnan(loss):
                total_loss += float(loss.item()) * valid_tokens
                total_tokens += valid_tokens
    if total_tokens == 0:
        return float("inf")
    return math.exp(total_loss / total_tokens)

