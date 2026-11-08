"""Shifted-label padding masking and AMP-safe fine-tuning recovery."""

from __future__ import annotations

from typing import Dict, List


def mask_padding_labels(input_ids: List[int], attention_mask: List[int], ignore_index: int = -100) -> List[int]:
    """Replace padded token positions with -100 so causal LM cross-entropy ignores padding."""
    if len(input_ids) != len(attention_mask):
        raise ValueError("input_ids and attention_mask must have identical lengths")
    return [tok_id if mask == 1 else ignore_index for tok_id, mask in zip(input_ids, attention_mask)]


def tokenize_causal_texts(texts: List[str], tokenizer, max_length: int = 512) -> Dict[str, List[List[int]]]:
    """Filter empty text rows, tokenize with max_length padding, and build masked labels."""
    clean_texts = [t for t in texts if t and t.strip()]
    if not clean_texts:
        return {"input_ids": [], "attention_mask": [], "labels": []}
    encoded = tokenizer(
        clean_texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )
    labels = [
        mask_padding_labels(ids, mask)
        for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])
    ]
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": labels,
    }
