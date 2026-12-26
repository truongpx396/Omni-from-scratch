"""Overfit test for Chapter 21: the Thinker memorizes one conversation of every kind."""

import torch

from omni.omni_model.posttrain import collate_omni, omni_reply


def test_thinker_memorizes_one_conversation_per_kind(parts, conversations):
    cfg, tok, thinker = parts
    torch.manual_seed(0)
    batch, labels = collate_omni(conversations, tok, thinker, cfg)
    opt = torch.optim.AdamW(thinker.parameters(), lr=3e-3)
    for _ in range(200):
        loss = thinker(batch, labels)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.05
    messages, raw = conversations[0]  # the image question, answered through the chat path
    assert omni_reply(thinker, tok, cfg, messages[:1], raw) == messages[1]["content"]
