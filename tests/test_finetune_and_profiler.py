import math
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from optigpt.finetune import mask_padding_labels, tokenize_causal_texts
from optigpt.profiler import benchmark_generation_latency, compute_shifted_perplexity


class DummyTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, texts, truncation=True, padding="max_length", max_length=8):
        ids, masks = [], []
        for t in texts:
            toks = [min(127, (ord(c) % 120) + 1) for c in t[:max_length]]
            pad = max_length - len(toks)
            ids.append(toks + [0] * pad)
            masks.append([1] * len(toks) + [0] * pad)
        return {"input_ids": ids, "attention_mask": masks}


def test_mask_padding_labels():
    assert mask_padding_labels([10, 20, 0, 0], [1, 1, 0, 0]) == [10, 20, -100, -100]


def test_mask_padding_labels_length_mismatch():
    with pytest.raises(ValueError):
        mask_padding_labels([1, 2], [1])


def test_tokenize_causal_texts_filters_whitespace():
    tok = DummyTokenizer()
    out = tokenize_causal_texts(["", "   ", "hello", "ai"], tok, max_length=6)
    assert len(out["input_ids"]) == 2
    assert out["labels"][1][-4:] == [-100, -100, -100, -100]


def test_shifted_perplexity_and_latency():
    cfg = GPT2Config(vocab_size=128, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    model = GPT2LMHeadModel(cfg).eval()
    batches = [torch.tensor([[1, 2, 3, 4, 0, 0]]), torch.tensor([[5, 6, 7, 8, 9, 10]])]
    ppl = compute_shifted_perplexity(model, batches, pad_token_id=0)
    assert math.isfinite(ppl) and ppl > 1.0
    stats = benchmark_generation_latency(model, torch.tensor([[1, 2, 3]]), max_new_tokens=4, num_warmup=1, num_runs=2)
    assert stats["median_ms_per_tok"] > 0
    assert stats["throughput_tok_s"] > 0
