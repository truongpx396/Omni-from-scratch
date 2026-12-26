"""Overfit test for Chapter 20: the Thinker memorizes one example of each modality."""

import torch


def test_thinker_memorizes_one_example_per_modality(parts, mixed_batch):
    cfg, tok, thinker = parts
    torch.manual_seed(0)
    batch, labels = mixed_batch(cfg, tok, thinker)
    opt = torch.optim.AdamW(thinker.parameters(), lr=3e-3)
    for _ in range(150):
        loss = thinker(batch, labels)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.05
