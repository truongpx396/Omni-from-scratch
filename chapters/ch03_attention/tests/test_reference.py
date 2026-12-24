"""Reference tests: our attention must match trusted implementations and hand-computed values."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def test_tiny_example_matches_hand_calculation(chapter):
    """Section 2: the 3-word example matches the numbers worked out on paper."""
    expected = torch.tensor([[0.8446, 0.5777], [0.5777, 0.8446], [0.7881, 0.7881]])
    assert torch.allclose(chapter["tiny_output"], expected, atol=1e-4)


def test_causal_mask_is_lower_triangle(attn):
    """Token i may look at token j only when j <= i."""
    mask = attn.causal_mask(5)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, torch.tril(torch.ones(5, 5, dtype=torch.bool)))


@pytest.mark.parametrize("causal", [True, False])
def test_attention_matches_sdpa(attn, causal):
    """Our attention() equals PyTorch's scaled_dot_product_attention within 1e-5."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 5, 4) for _ in range(3))
    mask = attn.causal_mask(5) if causal else None
    ours = attn.attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert torch.allclose(ours, ref, atol=1e-5)


@pytest.mark.parametrize("fused", [False, True])
def test_multihead_matches_nn_multiheadattention(attn, fused):
    """With copied weights, our layer equals nn.MultiheadAttention (causal) within 1e-5."""
    torch.manual_seed(0)
    ours = attn.MultiHeadAttention(d_model=32, n_heads=4, fused=fused).eval()
    ref = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(ours.qkv.weight)
        ref.in_proj_bias.copy_(ours.qkv.bias)
        ref.out_proj.load_state_dict(ours.out.state_dict())
    x = torch.randn(2, 10, 32)
    expected, _ = ref(x, x, x, attn_mask=~attn.causal_mask(10), need_weights=False)
    assert torch.allclose(ours(x), expected, atol=1e-5)


def test_no_future_leakage(attn):
    """Changing token t+1 never changes the outputs for tokens 0..t."""
    torch.manual_seed(0)
    layer = attn.MultiHeadAttention(d_model=16, n_heads=2).eval()
    x = torch.randn(1, 6, 16)
    base = layer(x)
    for t in range(5):
        changed = x.clone()
        changed[0, t + 1:] += 50.0
        assert torch.allclose(layer(changed)[0, : t + 1], base[0, : t + 1], atol=1e-6)


def test_head_count_must_divide_width(attn):
    """A width that does not split evenly into heads is rejected with a clear message."""
    with pytest.raises(AssertionError, match="split evenly"):
        attn.MultiHeadAttention(d_model=10, n_heads=3)
