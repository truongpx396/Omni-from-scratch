"""Overfit test: the duplex model memorizes 2 dialogues, both tracks and words."""

import numpy as np
import torch

from omni.audio.duplex import DuplexModel
from omni.data.multimodal.synth_duplex import NO_WORD, make_dialogue
from omni.tokenizers.codec_scratch import SpeechCodec


def test_duplex_model_memorizes_two_dialogues():
    torch.manual_seed(0)
    codec = SpeechCodec(width=8, dim=16, n_codebooks=2, n_codes=32).eval()
    dialogues = [make_dialogue(s) for s in (1, 2)]
    with torch.no_grad():
        user = codec.encode(torch.as_tensor(np.stack([d["user"] for d in dialogues])))
        own = codec.encode(torch.as_tensor(np.stack([d["model"] for d in dialogues])))
    words = torch.tensor([d["text"] for d in dialogues])
    batch = {"user": user, "own": torch.cat([torch.full((2, 2, 1), 32), own[:, :, :-1]], 2),
             "words": torch.cat([torch.full((2, 1), NO_WORD + 1), words[:, :-1]], 1)}
    model = DuplexModel(2, 32, 64, 2, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = model(batch, {"codes": own, "words": words})[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < 0.05
