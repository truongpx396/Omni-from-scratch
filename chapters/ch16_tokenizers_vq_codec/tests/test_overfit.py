"""Overfit test: the from-scratch codec reconstructs 2 clips far better than silence."""

import torch
import torch.nn.functional as F

from omni.audio.losses import multi_scale_stft_loss
from omni.data.multimodal.audio_text import make_tone_utterance
from omni.tokenizers.codec_scratch import SpeechCodec


def test_codec_reconstructs_two_clips():
    torch.manual_seed(0)
    waves = [torch.as_tensor(make_tone_utterance(s)["audio"]) for s in (3, 4)]
    clips = torch.stack([F.pad(w, (0, 12800 - len(w)))[:12800] for w in waves])  # 0.8 s each
    codec = SpeechCodec(width=32, dim=64, n_codebooks=4, n_codes=64)
    opt = torch.optim.AdamW(codec.parameters(), lr=2e-3)
    for _ in range(300):
        loss = codec(clips, clips)[1]
        loss.backward()
        opt.step()
        opt.zero_grad()
    codec.eval()
    with torch.no_grad():
        error = multi_scale_stft_loss(codec(clips)[0], clips)
        silence = multi_scale_stft_loss(torch.zeros_like(clips), clips)
    assert error < 0.3 * silence, (error.item(), silence.item())
