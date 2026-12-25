"""Equivalence checks for Chapter 11: merged LoRA equals the adapter; full rank matches any update."""

import torch

from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.lora import LoRALinear, adapters, add_lora, fit_delta, strip_adapters


def tiny_model():
    """A small modern model with grouped-query attention."""
    torch.manual_seed(0)
    c = ModernConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2)
    return ModernGPT(c)


def test_merged_lora_gives_the_same_logits_as_base_plus_adapter():
    model, ids = tiny_model(), torch.randint(0, 64, (2, 10))
    base_logits = model(ids)[0]
    add_lora(model, r=4, alpha=8, targets="all-linear")
    assert torch.equal(model(ids)[0], base_logits)  # B starts at zero
    for layer in adapters(model):
        torch.nn.init.normal_(layer.B, std=0.1)
    separate = model(ids)[0]
    for layer in adapters(model):
        layer.merge()
    assert torch.allclose(model(ids)[0], separate, atol=1e-5)
    for layer in adapters(model):
        layer.unmerge()
    assert torch.allclose(model(ids)[0], separate, atol=1e-5)
    plain = strip_adapters(model)
    assert not adapters(plain) and torch.allclose(plain(ids)[0], separate, atol=1e-5)


def test_only_adapters_train():
    model = tiny_model()
    add_lora(model, r=4, alpha=8, targets="attention")
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all(n.endswith((".A", ".B")) for n in names)
    assert all(".attn." in n for n in names)


def test_full_rank_lora_matches_a_full_fine_tune_update():
    torch.manual_seed(0)
    wanted = torch.randn(16, 16)  # the change a full fine-tune made to one weight matrix
    full = LoRALinear(torch.nn.Linear(16, 16, bias=False), r=16, alpha=16)
    fit_delta(full, wanted)
    assert torch.allclose(full.delta(), wanted, atol=1e-4)
    low = LoRALinear(torch.nn.Linear(16, 16, bias=False), r=1, alpha=1)
    fit_delta(low, wanted)
    assert (low.delta() - wanted).norm() / wanted.norm() > 0.5


def test_full_rank_lora_learns_what_full_fine_tuning_learns():
    torch.manual_seed(0)
    x = torch.randn(256, 8)
    target = torch.nn.Linear(8, 8, bias=False)
    layer = LoRALinear(torch.nn.Linear(8, 8, bias=False), r=8, alpha=8)
    opt = torch.optim.Adam([layer.A, layer.B], lr=0.03)
    for _ in range(800):
        loss = ((layer(x) - target(x).detach()) ** 2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 1e-4
