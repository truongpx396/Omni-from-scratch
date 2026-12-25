"""Overfit test: the Talker memorizes 4 text-to-speech pairs and speaks them frame-exact."""

import torch

from omni.audio.streaming import generate_offline
from omni.audio.talker import Talker, ThinkerTalker
from omni.data.multimodal.synth_speech import speak
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.tokenizers.codec_scratch import SpeechCodec


def test_talker_memorizes_four_pairs():
    torch.manual_seed(0)
    texts = ["stop", "go left", "yes no up", "off"]
    tok = BPETokenizer.train(" ".join(texts) * 20, 280)
    codec = SpeechCodec(width=8, dim=16, n_codebooks=3, n_codes=32).eval()
    thinker = ModernGPT(ModernConfig(vocab_size=tok.vocab_size, seq_len=32, d_model=32,
                                     n_layers=1, n_heads=4))
    model = ThinkerTalker(thinker, Talker(32, 3, 32, 64, 2, 4), tok.special["<|pad|>"], 6)
    with torch.no_grad():
        codes = [codec.encode(torch.as_tensor(speak(t))[None])[0] for t in texts]
    rows = [model.talker.targets(c) for c in codes]
    width = max(r.shape[1] for r in rows)
    targets = torch.full((4, 3, width), -100)
    steps = torch.full((4, 3, width), model.talker.pad)
    for i, r in enumerate(rows):
        targets[i, :, :r.shape[1]] = r
        steps[i, :, 0], steps[i, :, 1:r.shape[1]] = model.talker.start, r[:, :-1]
    cond = model.hidden([tok.encode(t) for t in texts])
    opt = torch.optim.AdamW(model.talker.parameters(), lr=3e-3)
    for _ in range(300):
        loss = model({"cond": cond, "steps": steps}, targets)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    model.eval()
    assert all(torch.equal(generate_offline(model, tok.encode(t)), c)
               for t, c in zip(texts, codes, strict=True))
