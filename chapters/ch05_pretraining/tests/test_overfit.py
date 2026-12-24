"""Overfit test: a tiny GPT memorizes one fixed batch."""

import torch


def test_tiny_gpt_memorizes_one_batch(tiny):
    torch.manual_seed(0)
    model = tiny["model"].train()
    x, y = tiny["data"].get_batch("train", 4, 16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
