"""Streaming generation yields exactly the frames of offline generation, even when sampling."""

import torch

from omni.audio.streaming import generate_offline, stream_frames
from omni.audio.talker import Talker, ThinkerTalker
from omni.nn.modern.model import ModernConfig, ModernGPT


def test_streaming_equals_offline_under_a_fixed_seed():
    torch.manual_seed(0)
    thinker = ModernGPT(ModernConfig(vocab_size=50, seq_len=32, d_model=32, n_layers=1, n_heads=4))
    talker = Talker(32, n_codebooks=4, codebook_size=16, d_model=32, n_layers=1, n_heads=2)
    model = ThinkerTalker(thinker, talker, pad_id=0, cond_len=4).eval()
    for temperature in (0.0, 1.0):
        streamed = list(stream_frames(model, [3, 4], 12, temperature,
                                      torch.Generator().manual_seed(7)))
        offline = generate_offline(model, [3, 4], 12, temperature,
                                   torch.Generator().manual_seed(7))
        frames = torch.stack(streamed, dim=1) if streamed else offline[:, :0]
        assert torch.equal(frames, offline)
