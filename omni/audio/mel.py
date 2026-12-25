# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def read_wav(path):
    """A 16-bit PCM WAV file -> (mono float32 samples in [-1, 1], sample rate)."""
    with wave.open(str(Path(path)), "rb") as f:
        assert f.getsampwidth() == 2, "only 16-bit WAV files"
        rate, channels, raw = f.getframerate(), f.getnchannels(), f.readframes(f.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return torch.from_numpy(samples), rate


def stft(x, n_fft=400, hop=160):
    """(..., samples) -> (..., n_fft // 2 + 1 frequencies, frames), complex, like torch.stft."""
    shape, length = x.shape[:-1], x.shape[-1]
    flat = F.pad(x.reshape(-1, 1, length), (n_fft // 2, n_fft // 2), mode="reflect")
    frames = flat[:, 0].unfold(-1, n_fft, hop)  # (N, frames, n_fft): overlapping slices
    window = torch.hann_window(n_fft, device=x.device)
    spectrum = torch.fft.rfft(frames * window, dim=-1)  # (N, frames, n_fft // 2 + 1)
    return spectrum.transpose(1, 2).reshape(*shape, n_fft // 2 + 1, -1)


def hz_to_mel(f, scale="slaney"):
    """Frequency in hertz -> mels ('htk': 2595 log10(1 + f / 700); 'slaney': linear, then log)."""
    f = np.asarray(f, dtype=np.float64)
    if scale == "htk":
        return 2595 * np.log10(1 + f / 700)
    log_part = 15 + np.log(np.maximum(f, 1e-10) / 1000) / (np.log(6.4) / 27)
    return np.where(f >= 1000, log_part, f / (200 / 3))


def mel_to_hz(m, scale="slaney"):
    """The inverse of hz_to_mel."""
    m = np.asarray(m, dtype=np.float64)
    if scale == "htk":
        return 700 * (10 ** (m / 2595) - 1)
    return np.where(m >= 15, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)), m * (200 / 3))


def mel_filterbank(n_mels=80, n_fft=400, sample_rate=16000, scale="slaney"):
    """(n_mels, n_fft // 2 + 1) triangular filters, evenly spaced in mels, each with area 1."""
    freqs = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(0, hz_to_mel(sample_rate / 2, scale), n_mels + 2), scale)
    rising = (freqs[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - freqs[None]) / (edges[2:] - edges[1:-1])[:, None]
    weights = np.maximum(0, np.minimum(rising, falling))
    weights *= (2 / (edges[2:] - edges[:-2]))[:, None]  # wider bands are scaled down
    return torch.tensor(weights, dtype=torch.float32)


def log_mel(x, n_mels=80, n_fft=400, hop=160, sample_rate=16000):
    """Waveform (..., samples) -> log-mel spectrogram (..., n_mels, samples // hop), as Whisper."""
    power = stft(x, n_fft, hop)[..., :-1].abs() ** 2
    mel = mel_filterbank(n_mels, n_fft, sample_rate).to(x.device) @ power
    logs = mel.clamp(min=1e-10).log10()
    logs = torch.maximum(logs, logs.amax(dim=(-2, -1), keepdim=True) - 8.0)
    return (logs + 4.0) / 4.0
