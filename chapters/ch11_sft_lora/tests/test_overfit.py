"""Overfit test: fine-tuning teaches a tiny model four conversations, reply for reply."""

import torch

from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.train.chat_template import IGNORE, encode_chat
from omni.train.sft import reply

PAIRS = [("Say cat two times.", "cat cat"), ("Reverse these words: sun moon", "moon sun"),
         ("Put the word ship in quotes.", '"ship"'), ("Write the word hat in capital letters.",
                                                       "HAT")]


def test_sft_memorizes_four_conversations():
    torch.manual_seed(0)
    tok = BPETokenizer.train(" ".join(q + " " + a for q, a in PAIRS) * 10, 300)
    model = ModernGPT(ModernConfig(vocab_size=tok.vocab_size, seq_len=64, d_model=48, n_layers=2,
                                   n_heads=4))
    chats = [[{"role": "user", "content": q}, {"role": "assistant", "content": a}]
             for q, a in PAIRS]
    rows = [encode_chat(tok, c) for c in chats]
    width = max(len(ids) for ids, _ in rows) - 1
    x = torch.full((4, width), tok.special["<|pad|>"])
    y = torch.full((4, width), IGNORE)
    for i, (ids, labels) in enumerate(rows):
        x[i, :len(ids) - 1], y[i, :len(labels) - 1] = torch.tensor(ids[:-1]), torch.tensor(labels[1:])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        loss = model(x, y)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert all(reply(model, tok, c[:1]) == a for c, (_, a) in zip(chats, PAIRS, strict=True))
