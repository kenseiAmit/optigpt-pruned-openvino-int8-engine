"""Deterministic causal language model loading and padding alignment."""

from __future__ import annotations

from typing import Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_reproducible_seed(seed: int = 42) -> None:
    """Seed CPU and CUDA RNGs for repeatable pruning and evaluation."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_padding_tokens(tokenizer, model) -> None:
    """Align tokenizer and model padding IDs with EOS for causal LM batching."""
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    if hasattr(model, "config"):
        model.config.pad_token_id = getattr(tokenizer, "eos_token_id", model.config.pad_token_id)


def load_causal_lm(
    model_id: str = "gpt2",
    precision: str = "fp16",
    device: str | None = None,
    seed: int = 42,
) -> Tuple[object, torch.nn.Module]:
    """Load a causal LM and tokenizer in FP16 or FP32 on the requested device."""
    set_reproducible_seed(seed)
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if (precision == "fp16" and target.type == "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, attn_implementation="eager")
    if dtype == torch.float16:
        model = model.half()
    model = model.to(target)
    model.eval()
    prepare_padding_tokens(tokenizer, model)
    return tokenizer, model
