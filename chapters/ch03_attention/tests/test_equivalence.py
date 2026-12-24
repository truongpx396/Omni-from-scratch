"""Equivalence tests: each faster version computes the same function as the simple one."""

import pytest
import torch


@pytest.mark.parametrize("d_model,n_heads", [(8, 1), (32, 4), (64, 8)])
def test_looped_equals_batched(chapter, attn, d_model, n_heads):
    """LoopedMultiHead (readable) == MultiHeadAttention (batched) after copying weights."""
    torch.manual_seed(0)
    looped = chapter["LoopedMultiHead"](d_model=d_model, n_heads=n_heads)
    batched = attn.MultiHeadAttention(d_model=d_model, n_heads=n_heads)
    chapter["copy_looped_into_batched"](looped, batched)
    x = torch.randn(2, 7, d_model)
    assert torch.allclose(looped(x, mask=attn.causal_mask(7)), batched(x), atol=1e-5)


@pytest.mark.parametrize("causal", [True, False])
def test_naive_equals_fused(attn, causal):
    """fused=True (PyTorch kernel) == fused=False (our code) with the same weights."""
    torch.manual_seed(0)
    naive = attn.MultiHeadAttention(d_model=64, n_heads=8, causal=causal).eval()
    fused = attn.MultiHeadAttention(d_model=64, n_heads=8, causal=causal, fused=True).eval()
    fused.load_state_dict(naive.state_dict())
    x = torch.randn(3, 12, 64)
    assert torch.allclose(naive(x), fused(x), atol=1e-5)


def test_dropout_only_active_in_training(attn):
    """Dropout changes outputs in training mode but never in eval mode."""
    torch.manual_seed(0)
    layer = attn.MultiHeadAttention(d_model=32, n_heads=4, dropout=0.5)
    x = torch.randn(2, 8, 32)
    layer.eval()
    assert torch.equal(layer(x), layer(x))
    layer.train()
    assert not torch.allclose(layer(x), layer(x))
