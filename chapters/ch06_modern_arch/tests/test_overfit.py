"""Overfit test: the modern model (with MoE) memorizes one batch."""

import torch

from omni.nn.modern.model import ModernConfig, ModernGPT


def test_modern_moe_model_memorizes_one_batch():
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=30, seq_len=16, d_model=32, n_layers=2, n_heads=4,
                                   n_kv_heads=2, n_experts=4, top_k=2))
    x = torch.randint(0, 30, (4, 16))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
