"""Each speed-up keeps the math: same losses, outputs and gradients as the plain version."""

import math

import pytest
import torch
import torch.nn.functional as F

from omni.core.device import capabilities
from omni.nn.attention import attention, causal_mask
from omni.nn.gpt import GPT, GPTConfig
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.precision import autocast_factory

TINY = GPTConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4)


def batch(seed=0, size=8):
    """A fixed random batch of token ids and shifted targets."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 64, (size, 17), generator=g)
    return tokens[:, :-1], tokens[:, 1:]


def pattern_batch(step, size=16):
    """A fresh batch each step from a learnable rule: next token = (3 * token + 1) mod 64."""
    g = torch.Generator().manual_seed(step)
    tokens = [torch.randint(0, 64, (size,), generator=g)]
    for _ in range(16):
        tokens.append((3 * tokens[-1] + 1) % 64)
    tokens = torch.stack(tokens, dim=1)
    return tokens[:, :-1], tokens[:, 1:]


def train_losses(dtype, steps=50):
    """Losses of a tiny GPT trained for `steps` steps on fresh batches, at the given precision."""
    torch.manual_seed(0)
    model = GPT(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    autocast, losses = autocast_factory(dtype), []
    for step in range(steps):
        x, y = pattern_batch(step)
        with autocast():
            loss = model(x, y)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    return losses


def test_bf16_loss_within_one_percent_of_fp32_after_50_steps():
    fp32, bf16 = train_losses("fp32"), train_losses("bf16")
    late32, late16 = sum(fp32[-10:]) / 10, sum(bf16[-10:]) / 10
    assert abs(late16 - late32) / late32 < 0.01
    assert late16 < bf16[0] * 0.8  # and it still learns


def test_fused_attention_matches_naive():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 64, 32) for _ in range(3))
    naive = attention(q, k, v, causal_mask(64))
    fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(naive, fused, atol=1e-5)
    # bf16 keeps about 3 significant digits, so both bf16 versions agree with fp32 to ~1e-2.
    low = F.scaled_dot_product_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), is_causal=True)
    assert (low.float() - naive).abs().max() < 3e-2


def test_fused_attention_model_matches_naive_model():
    torch.manual_seed(0)
    naive = GPT(GPTConfig(**{**TINY.__dict__, "fused_attention": False}))
    fused = GPT(TINY)
    fused.load_state_dict(naive.state_dict())
    x, _ = batch()
    assert torch.allclose(naive(x)[0], fused(x)[0], atol=1e-4)


def test_compile_matches_eager():
    if not capabilities(torch.device("cpu")).compile_supported:
        pytest.skip("torch.compile is not supported on this platform")
    torch.manual_seed(0)
    model, (x, y) = GPT(TINY), batch()
    eager = model(x, y)[1]
    try:
        model.compile()
        compiled = model(x, y)[1]
    except Exception as exc:  # a missing C++ compiler shows up only when compiling
        pytest.skip(f"torch.compile could not run here: {exc.__class__.__name__}")
    assert math.isclose(eager.item(), compiled.item(), abs_tol=1e-4)


def test_gradient_checkpointing_gives_identical_gradients():
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4,
                                   n_kv_heads=2))
    x, y = batch()

    def grads():
        """Flattened gradients of one backward pass."""
        model.zero_grad()
        model(x, y)[1].backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    plain = grads()
    model.gradient_checkpointing = True
    assert torch.equal(plain, grads())


def test_fused_adamw_matches_unfused():
    torch.manual_seed(0)
    a = [torch.randn(16, 16, requires_grad=True) for _ in range(3)]
    b = [p.detach().clone().requires_grad_() for p in a]
    fused = torch.optim.AdamW(a, lr=1e-2, weight_decay=0.1, fused=True)
    plain = torch.optim.AdamW(b, lr=1e-2, weight_decay=0.1, foreach=False)
    for _ in range(10):
        for p, q in zip(a, b, strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        fused.step()
        plain.step()
    assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(a, b, strict=True))
