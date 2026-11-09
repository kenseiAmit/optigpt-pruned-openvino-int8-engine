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


def benchmark_generation_latency(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 16,
    num_warmup: int = 1,
    num_runs: int = 5,
    pad_token_id: int = 0,
) -> Dict[str, Any]:
    """Benchmark per-token generation latency with median, std, and IQR statistics."""
    device = next(model.parameters()).device
    model.eval()
    prompt_ids = input_ids.to(device)
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model.generate(
                prompt_ids,
                min_new_tokens=max_new_tokens,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(
                prompt_ids,
                min_new_tokens=max_new_tokens,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms / max(1, max_new_tokens))
    arr = np.asarray(latencies, dtype=np.float64)
    median = float(np.median(arr))
    return {
        "median_ms_per_tok": median,
        "throughput_tok_s": 1000.0 / median if median > 0 else 0.0,
        "std_ms": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "iqr_ms": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "runs": [float(x) for x in arr],
    }
