import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from optigpt.pruning import compute_head_prune_plan, count_parameters, prune_attention_heads


def make_tiny_gpt2() -> GPT2LMHeadModel:
    cfg = GPT2Config(vocab_size=128, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    return GPT2LMHeadModel(cfg)


@pytest.mark.parametrize("frac,expected_heads", [(0.25, 2), (0.5, 4), (0.0, 0)])
def test_compute_head_prune_plan(frac, expected_heads):
    plan = compute_head_prune_plan(n_layer=4, n_head=8, prune_fraction=frac)
    if expected_heads == 0:
        assert plan == {}
    else:
        assert len(plan) == 4
        assert all(len(v) == expected_heads for v in plan.values())


def test_invalid_prune_fraction_raises():
    with pytest.raises(ValueError):
        compute_head_prune_plan(n_layer=2, n_head=4, prune_fraction=1.0)


def test_prune_attention_heads_reduces_parameters():
    model = make_tiny_gpt2()
    before = count_parameters(model)
    pruned, summary = prune_attention_heads(model, prune_fraction=0.25)
    assert summary.params_before == before
    assert summary.params_after < before
    assert summary.heads_pruned_per_layer == 1
    assert summary.reduction_pct > 0.0
    out = pruned(torch.randint(0, 128, (1, 8)))
    assert out.logits.shape == (1, 8, 128)
