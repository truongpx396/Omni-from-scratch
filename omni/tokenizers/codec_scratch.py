# GENERATED from chapters/ch16_tokenizers_vq_codec/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch16_tokenizers_vq_codec (see its README for the explanation)."""

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.audio.losses import multi_scale_stft_loss
from omni.core.device import DEVICE
from omni.tokenizers.rvq import ResidualVQ


def bitrate(n_codebooks, codebook_size, frame_rate):
    """Bits per second of a codec: codebooks x log2(codebook size) x frames per second."""
    return n_codebooks * math.log2(codebook_size) * frame_rate


class SpeechCodec(nn.Module):
    """Waveform -> frames of residual codes -> waveform, at sample_rate / prod(strides) frames/s."""

    def __init__(self, width=32, dim=64, n_codebooks=8, n_codes=1024, strides=(4, 4, 8, 10),
                 sample_rate=16000):
        super().__init__()
        self.hop, self.sample_rate = math.prod(strides), sample_rate
        self.frame_rate = sample_rate / self.hop
        encoder, channels = [nn.Conv1d(1, width, 7, padding=3), nn.ELU()], [width]
        for s in strides:
            out = min(channels[-1] * 2, 128)
            encoder += [nn.Conv1d(channels[-1], out, 2 * s, stride=s, padding=s // 2), nn.ELU()]
            channels.append(out)
        self.encoder = nn.Sequential(*encoder, nn.Conv1d(channels[-1], dim, 3, padding=1))
        decoder = [nn.Conv1d(dim, channels[-1], 7, padding=3), nn.ELU()]
        steps = zip(reversed(strides), channels[:0:-1], channels[-2::-1], strict=True)
        for s, c_in, c_out in steps:
            decoder += [nn.ConvTranspose1d(c_in, c_out, 2 * s, stride=s, padding=s // 2), nn.ELU()]
        self.decoder = nn.Sequential(*decoder, nn.Conv1d(width, 1, 7, padding=3), nn.Tanh())
        self.rvq = ResidualVQ(n_codebooks, n_codes, dim)


def encode(self, wav, n_codebooks=None):
    """(B, samples) -> codes (B, n_codebooks, frames)."""
    _, codes, _ = self.rvq(self.encoder(wav[:, None]).transpose(1, 2), n_codebooks)
    return codes.transpose(1, 2)


def decode(self, codes):
    """(B, k, frames) codes -> (B, frames x hop) waveform."""
    return self.decoder(self.rvq.decode(codes.transpose(1, 2)).transpose(1, 2))[:, 0]


def codec_forward(self, wav, targets=None, n_codebooks=None):
    """Reconstruct wav; the loss is multi-scale STFT + L1 + commitment."""
    quantized, _, commitment = self.rvq(self.encoder(wav[:, None]).transpose(1, 2), n_codebooks)
    recon = self.decoder(quantized.transpose(1, 2))[:, 0]
    if targets is None:
        return recon, None
    loss = multi_scale_stft_loss(recon, targets) + F.l1_loss(recon, targets) + commitment
    return recon, loss


SpeechCodec.encode, SpeechCodec.decode, SpeechCodec.forward = encode, decode, codec_forward


class AudioCrops:
    """Fixed-length waveform crops for Chapter 05's loop: (crops, crops)."""

    def __init__(self, source, seconds, hop, sample_rate=16000, seed=0):
        from omni.data.multimodal.audio_text import load_audio_records
        self.length = max(1, round(seconds * sample_rate / hop)) * hop
        self.records = None if source.startswith("synthetic:") else load_audio_records(source)
        self.source, self.rng, self.meta = source, random.Random(seed), {}

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Random crops (training) or the start of fixed clips (validation)."""
        from omni.data.multimodal.audio_text import synthetic
        rng = self.rng if split == "train" else random.Random(10**6)
        crops = []
        for _ in range(batch_size):
            wave = torch.as_tensor(synthetic(self.source, rng.randrange(10**6))["audio"]
                                   if self.records is None else rng.choice(self.records)["audio"])
            wave = F.pad(wave, (0, max(0, self.length - len(wave))))
            start = rng.randrange(len(wave) - self.length + 1) if split == "train" else 0
            crops.append(wave[start:start + self.length])
        crops = torch.stack(crops).to(device)
        return crops, crops


def train_codec(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a speech codec from scratch on data.path; return (model, data, summary)."""
    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.train.loop import train

    seed_everything(cfg.run.seed)
    c = cfg.codec
    model = SpeechCodec(c.width, c.dim, c.n_codebooks, c.codebook_size, tuple(c.strides),
                        c.sample_rate)
    source = cfg.data.path or "synthetic:tones"
    source = source if source.startswith("synthetic:") else str(cfg.resolve(source))
    data = AudioCrops(source, c.crop_seconds, model.hop, c.sample_rate, cfg.run.seed)
    return model, data, train(model, data, cfg, hooks, make_run_dir(cfg), resume, device)
