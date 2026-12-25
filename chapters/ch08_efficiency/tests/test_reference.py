"""Reference checks: Muon's orthogonalization, parameter grouping, the MFU formula and the hooks."""

from pathlib import Path

import pytest
import torch

from omni.bench.harness import format_table, mfu, skip_reason
from omni.core.config import load_config
from omni.nn.gpt import GPT, GPTConfig
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.hooks import hooks_from_config
from omni.train.optim.build import build_optimizer, split_params
from omni.train.optim.muon import MuonAdamW, newton_schulz

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.toml"


@pytest.mark.parametrize("shape", [(128, 32), (32, 256), (64, 64)])
def test_newton_schulz_puts_singular_values_in_a_band(shape):
    """Five rounds land singular values in about [0.68, 1.13] (the polynomial's band)."""
    torch.manual_seed(0)
    g = torch.randn(*shape)
    if shape[0] == shape[1]:  # a random square matrix has near-zero singular values; avoid them
        u, _, v = torch.linalg.svd(g)
        g = u @ torch.diag(torch.linspace(0.1, 3.0, shape[0])) @ v
    s = torch.linalg.svdvals(newton_schulz(g))
    assert s.min() > 0.65 and s.max() < 1.2


def test_muon_gets_hidden_matrices_and_adamw_gets_the_rest():
    model = ModernGPT(ModernConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=1, n_heads=4))
    muon, adamw = split_params(model)
    name = {id(p): n for n, p in model.named_parameters()}
    assert sorted(name[id(p)] for p in muon) == sorted(
        f"blocks.0.{m}.weight" for m in ("attn.q", "attn.k", "attn.v", "attn.out", "ffn.gate",
                                         "ffn.up", "ffn.down"))
    assert sorted(name[id(p)] for p in adamw) == ["blocks.0.norm1.weight", "blocks.0.norm2.weight",
                                                  "norm.weight", "tok_emb.weight"]


def test_mfu_formula():
    assert mfu(100_000, 6e8, 165e12) == pytest.approx(0.3636, abs=1e-4)


def test_adamw_part_of_muonadamw_equals_torch_adamw():
    torch.manual_seed(0)
    a = [torch.randn(8, 8, requires_grad=True), torch.randn(8, requires_grad=True)]
    b = [p.detach().clone().requires_grad_() for p in a]
    ours = MuonAdamW([{"params": a, "weight_decay": 0.1}], lr=1e-2)
    ref = torch.optim.AdamW(b, lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1, foreach=False)
    for _ in range(5):
        for p, q in zip(a, b, strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        ours.step()
        ref.step()
    assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(a, b, strict=True))


def test_muon_step_size_follows_lr_times_lr_scale():
    w = torch.zeros(4, 4, requires_grad=True)
    opt = MuonAdamW([{"params": [w], "use_muon": True, "lr_scale": 5.0}], lr=0.01, momentum=0.0)
    w.grad = torch.eye(4)
    opt.step()
    s = torch.linalg.svdvals(w.detach())
    assert torch.all((s > 0.05 * 0.65) & (s < 0.05 * 1.2))  # lr 0.01 x scale 5 = 0.05 per value


def test_build_optimizer_follows_optim_name():
    model = GPT(GPTConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=1, n_heads=4))
    for name, kind in [("adamw", torch.optim.AdamW), ("muon+adamw", MuonAdamW),
                       ("sgd", torch.optim.SGD)]:
        assert isinstance(build_optimizer(model, load_config(SMOKE, [f"optim.name={name}"])), kind)
    fused = build_optimizer(model, load_config(SMOKE, ["optim.fused=true"]))
    assert fused.defaults["fused"] is True


def test_hooks_from_config_switch_precision_and_checkpointing():
    cfg = load_config(SMOKE, ["precision.dtype=bf16", "train.grad_checkpointing=true"])
    hooks = hooks_from_config(cfg)
    with hooks.autocast():
        assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
    model = ModernGPT(ModernConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=1, n_heads=4))
    assert hooks.wrap_model(model).gradient_checkpointing is True


def test_ladder_skips_what_the_device_cannot_speed_up_and_formats_rows():
    assert skip_reason(["precision.dtype=bf16"], "cpu") == "bf16 is slow on this device"
    assert skip_reason(["optim.fused=true"], "cpu") is None
    table = format_table([{"name": "base", "tokens_per_s": 100.0, "val_loss": 5.0},
                          {"name": "fast", "tokens_per_s": 250.0, "val_loss": 4.9, "peak_gb": 3.21},
                          {"name": "bf16", "skipped": "slow"}])
    assert "| fast | 250 | 2.50x | 4.900 | 3.2 GB |" in table and "skipped: slow" in table
    assert "| base | 100 | 1.00x | 5.000 | n/a |" in table
