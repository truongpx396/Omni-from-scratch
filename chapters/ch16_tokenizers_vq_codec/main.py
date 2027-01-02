# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 16: Discrete tokenizers for images and audio
#
# **In one sentence:** you will turn pictures and sound into short sequences of whole numbers, so a
# language model can write them the way it writes words.
#
# **Everyday analogy:** a paint-by-numbers kit replaces every color with a number from a small
# palette. The picture loses a little detail, but anyone can repaint it from the numbers alone.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Image or sound] --> B[Encoder]
#     B --> C[Quantizer: nearest palette entry]
#     C --> D[Codes: whole numbers]
#     D --> E[Decoder]
#     E --> F[Image or sound again]
#     D --> G[Language model writes codes]
#     classDef media fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,F media
#     class B,C,E model
#     class D,G out
# ```
#
# Chapters 13 to 15 fed images and sound *into* a language model as vectors. To make a model
# *produce* speech or images, it needs something it can predict one step at a time: discrete
# tokens. A **tokenizer** for media is an autoencoder with a quantizer in the middle. The encoder
# compresses, the quantizer snaps each vector to the nearest entry of a learned **codebook**, and the
# decoder rebuilds the input from those entries alone.

# %% [markdown]
# > ⚠️ **Responsible use:** speech tokenizers and codecs are building blocks of voice generation.
# > This curriculum uses only synthetic voices and openly licensed recordings of consenting readers.
# > Never use these tools to imitate a real person's voice without their explicit consent, and label
# > generated audio as generated.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | build vector quantization with the straight-through trick, a small image tokenizer, finite scalar quantization, residual quantization, and a neural speech codec trained from scratch |
# | **You need** | Chapter 14 (audio features) and Chapter 13 (images) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 4 minutes on a laptop CPU. Full runs: about 12 hours on one 24 GB GPU. |
# | **Tracks** | required for every track except the practitioner fast path |

# %% [markdown]
# ## Setup
#
# We reuse Chapter 13's shape scenes as images, and Chapter 14's tone speech as sound: both can be
# generated without end.

# %%
import math
import os
import time

import torch

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
print("ready")

# %% [markdown]
# ## 1. Why discrete tokens?
#
# A language model ends in a softmax over a vocabulary: it picks one of a few thousand choices at
# each step. Pixels and audio samples are continuous, and there are far too many of them. A second
# of 16 kHz audio is 16,000 numbers; a model cannot write 16,000 steps per second.
#
# A tokenizer fixes both problems. It turns a second of speech into, say, 12.5 *frames*, each a
# few whole numbers from codebooks of 1,024 entries. Its **bitrate** says how much it keeps:
#
# bits per second = codebooks per frame × log2(codebook size) × frames per second
#
# **By hand:** 8 codebooks × log2(1,024) = 10 bits × 12.5 frames = 1,000 bits per second, 1 kbps.
# The raw audio is 16,000 × 16 bits = 256 kbps, so that is 256 times smaller.

# %% [markdown]
# ## 2. Vector quantization
#
# A **vector quantizer** keeps a codebook of K vectors. For each input vector it finds the closest
# codebook entry and outputs that entry, together with its index: the **code**.
#
# Two problems need tricks:
#
# - **No gradient:** "pick the nearest" has no slope. The **straight-through estimator** copies the
#   gradient from the output straight to the input, as if quantization were the identity.
# - **Moving the codebook:** we move each entry toward the average of the vectors that picked it,
#   with an **exponential moving average (EMA)**. Entries that nobody picks are **dead codes**; we
#   restart them on recent inputs.
#
# A **commitment loss** pulls the encoder's outputs toward their entries, so they do not drift away.
# This becomes `omni/tokenizers/vq.py`.

# %% tags=["export=omni/tokenizers/vq.py"]
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.core.device import DEVICE


class VectorQuantizer(nn.Module):
    """Snap vectors to the nearest of n_codes codebook entries (EMA updates, straight-through)."""

    def __init__(self, n_codes, dim, decay=0.99, beta=0.25, dead_below=0.1):
        super().__init__()
        self.decay, self.beta, self.dead_below = decay, beta, dead_below
        self.register_buffer("codebook", torch.randn(n_codes, dim) * 0.1)
        self.register_buffer("count", torch.ones(n_codes))  # EMA of how often each entry is picked
        self.register_buffer("total", self.codebook.clone())  # EMA of the vectors that picked it
        self.register_buffer("ready", torch.tensor(False))

    def nearest(self, flat):
        """Index of the closest codebook entry for each row of flat (squared distance)."""
        distance = (flat ** 2).sum(1, keepdim=True) - 2 * flat @ self.codebook.T \
            + (self.codebook ** 2).sum(1)
        return distance.argmin(1)

    def forward(self, z):
        """z (..., dim) -> (quantized z, codes (...), commitment loss)."""
        flat = z.reshape(-1, z.shape[-1])
        if self.training and not self.ready:  # start from real inputs, not random vectors
            self.codebook.copy_(flat[torch.randint(len(flat), (len(self.codebook),))].detach())
            self.total.copy_(self.codebook)
            self.ready.fill_(True)
        codes = self.nearest(flat)
        quantized = self.codebook[codes]
        if self.training:
            self.ema_update(flat.detach(), codes)
        loss = self.beta * F.mse_loss(flat, quantized.detach())
        quantized = flat + (quantized - flat).detach()  # straight-through: gradient skips the snap
        return quantized.view_as(z), codes.view(z.shape[:-1]), loss

# %% [markdown]
# The moving average. With decay d, each step keeps d of the old statistics and adds 1 − d of the
# new ones: how often each entry was picked, and the sum of the vectors that picked it. The entry
# becomes their average. Rarely picked entries restart on random inputs from this batch.

# %% tags=["export=omni/tokenizers/vq.py"]
@torch.no_grad()
def ema_update(self, flat, codes):
    """Move each entry toward the mean of its vectors; restart entries that are almost unused."""
    onehot = F.one_hot(codes, len(self.codebook)).type_as(flat)
    self.count.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
    self.total.mul_(self.decay).add_(onehot.T @ flat, alpha=1 - self.decay)
    self.codebook.copy_(self.total / self.count.clamp(min=1e-5)[:, None])
    dead = self.count < self.dead_below
    if dead.any():
        fresh = flat[torch.randint(len(flat), (int(dead.sum()),), device=flat.device)]
        self.codebook[dead], self.total[dead], self.count[dead] = fresh, fresh, 1.0


VectorQuantizer.ema_update = ema_update


def codebook_usage(codes, n_codes):
    """(share of entries used at least once, perplexity): how much of the codebook is alive."""
    counts = torch.bincount(codes.flatten(), minlength=n_codes).float()
    p = counts / counts.sum()
    perplexity = torch.exp(-(p[p > 0] * p[p > 0].log()).sum())
    return (counts > 0).float().mean().item(), perplexity.item()

# %% [markdown]
# **By hand:** a codebook with entries (0, 0) and (1, 1). The point (0.9, 0.7) is closer to (1, 1),
# so its code is 1. Check it, and check that the gradient flows through to the input.

# %%
from omni.tokenizers.vq import VectorQuantizer

vq = VectorQuantizer(2, 2).eval()
vq.codebook.copy_(torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
z = torch.tensor([[0.9, 0.7]], requires_grad=True)
quantized, codes, loss = vq(z)
quantized.sum().backward()
print("code", codes.tolist(), "output", quantized.tolist(),
      "gradient reaches input:", z.grad.tolist())

# %% [markdown]
# **Expected output**
#
# ```text
# code [1] output [[1.0, 1.0]] gradient reaches input: [[1.0, 1.0]]
# ```

# %% [markdown]
# ## 3. An image tokenizer
#
# Put the quantizer between a convolutional encoder and decoder, and you get a **vector-quantized
# (VQ)** **variational autoencoder (VAE)**, the VQ-VAE. Two stride-2 convolutions shrink a 64 × 64 image to a 16 × 16
# grid of vectors; each becomes one code. A decoder of transposed convolutions grows it back. The
# loss is the reconstruction error plus the commitment loss.
#
# The result: an image becomes 256 whole numbers, which a language model could write like a short
# paragraph. Chapter 19 does exactly that.

# %% tags=["export=omni/tokenizers/vq.py"]
class ImageVQVAE(nn.Module):
    """Convolutional encoder, vector quantizer, convolutional decoder: an image <-> a code grid."""

    def __init__(self, n_codes=512, dim=32, width=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1), nn.ReLU(), nn.Conv2d(width, 2 * width, 4, 2, 1),
            nn.ReLU(), nn.Conv2d(2 * width, dim, 1))
        self.vq = VectorQuantizer(n_codes, dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(dim, 2 * width, 3, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(2 * width, width, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(width, 3, 4, 2, 1), nn.Tanh())

    def encode(self, images):
        """(B, 3, H, W) in [-1, 1] -> (quantized (B, H/4, W/4, dim), codes (B, H/4, W/4), loss)."""
        return self.vq(self.encoder(images).permute(0, 2, 3, 1))

    def decode(self, codes):
        """(B, h, w) codes -> (B, 3, 4h, 4w) images."""
        return self.decoder(self.vq.codebook[codes].permute(0, 3, 1, 2))

    def forward(self, images, targets=None):
        """Reconstruct images; the loss is reconstruction error plus commitment."""
        quantized, _, commitment = self.encode(images)
        recon = self.decoder(quantized.permute(0, 3, 1, 2))
        loss = None if targets is None else F.mse_loss(recon, targets) + commitment
        return recon, loss

# %% [markdown]
# Training data and a training function for `omni train vq`. Each batch is fresh scenes, and the
# target is the input itself.

# %% tags=["export=omni/tokenizers/vq.py"]
class SceneImages:
    """Batches of Chapter 13's shape scenes for Chapter 05's loop: (images, images)."""

    def __init__(self, size=64, seed=0):
        import random
        self.size, self.rng, self.meta = size, random.Random(seed), {}

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Fresh scenes for training; a fixed set for validation."""
        from omni.data.multimodal.collate import to_images
        from omni.data.multimodal.image_text import make_scene

        seeds = ([self.rng.randrange(10**6) for _ in range(batch_size)] if split == "train"
                 else [10**6 + i for i in range(batch_size)])
        images = to_images([make_scene(s, self.size)["image"] for s in seeds], self.size)
        return images.to(device), images.to(device)


def train_vq_image(cfg, resume=None, hooks=None, device=DEVICE):
    """Train an image VQ-VAE on shape scenes; return (model, summary)."""
    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.train.loop import train

    seed_everything(cfg.run.seed)
    model = ImageVQVAE(cfg.codec.codebook_size, cfg.codec.dim, cfg.codec.width)
    data = SceneImages(cfg.vision.image_size, cfg.run.seed)
    return model, train(model, data, cfg, hooks, make_run_dir(cfg), resume, device)

# %% [markdown]
# Train it briefly, and measure the reconstruction error and how much of the codebook is in use.

# %%
from omni.core.config import load_config
from omni.tokenizers.vq import SceneImages, codebook_usage, train_vq_image

cfg = load_config("configs/vq_smoke.toml", ["run.out_dir=../../runs"])
if SMOKE:  # a quick run saves apart from the real one
    cfg.train.max_steps, cfg.eval.every_steps, cfg.run.name = 20, 20, "ch16-vq-quick"
start = time.perf_counter()
vqvae, result = train_vq_image(cfg)
images, _ = SceneImages(64).get_batch("val", 64)
with torch.no_grad():
    vqvae.eval()
    _, codes, _ = vqvae.encode(images)
    error = torch.nn.functional.mse_loss(vqvae.decode(codes), images).item()
used, perplexity = codebook_usage(codes, cfg.codec.codebook_size)
print(f"loss {result['first_loss']:.3f} -> {result['final_loss']:.4f} in "
      f"{time.perf_counter() - start:.0f} s; codes per image {codes[0].numel()}")
print(f"reconstruction error {error:.4f}; codebook used {used:.0%}, perplexity {perplexity:.0f}")

# %% [markdown]
# **Expected output** (times vary)
#
# ```text
# step    100 | loss 0.07211 | lr 0.001815
# ...
# step    400 | loss 0.00337 | lr 0.0002 | val_loss 0.003957
# loss 0.825 -> 0.0034 in 7 s; codes per image 256
# reconstruction error 0.0038; codebook used 43%, perplexity 27
# ```
#
# Within seconds the scenes come back almost exactly from 256 codes. Only 43% of the 256 entries
# are in use: flat colors and empty background need few distinct patches. Real photos use far more.

# %% [markdown]
# ## 4. Finite scalar quantization: no codebook at all
#
# Codebooks need care: averages, dead codes, restarts. **Finite scalar quantization (FSQ)** skips
# all of it. Squash each of a few dimensions into a small range, then round it to one of L levels.
# With levels (8, 5, 5, 5) there are 8 × 5 × 5 × 5 = 1,000 possible codes, and every one gets used,
# because there is nothing to die. Rounding uses the same straight-through trick.
#
# **By hand:** with 5 levels, a dimension is squashed to −2 … 2 and rounded, so 0.7 → 1 and −1.6 →
# −2. The code is a number in mixed base: digit 1 (base 8), then digits 2 to 4 (base 5). This
# becomes `omni/tokenizers/fsq.py`.

# %% tags=["export=omni/tokenizers/fsq.py"]
import math

import torch
import torch.nn as nn


class FSQ(nn.Module):
    """Finite scalar quantization: each dimension rounds to one of its levels; no codebook."""

    def __init__(self, levels=(8, 5, 5, 5)):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels))
        basis = [math.prod(levels[:i]) for i in range(len(levels))]  # mixed-radix place values
        self.register_buffer("basis", torch.tensor(basis))
        self.codebook_size = math.prod(levels)

    def bound(self, z):
        """Squash each dimension into a range with exactly `levels` whole numbers in it."""
        half = (self.levels - 1) * (1 + 1e-3) / 2
        offset = (self.levels % 2 == 0).float() * 0.5  # even level counts are not centered on 0
        return torch.tanh(z + torch.atanh(offset / half)) * half - offset

    def forward(self, z):
        """z (..., len(levels)) -> (quantized values in [-1, 1], codes (...))."""
        bounded = self.bound(z)
        rounded = bounded + (torch.round(bounded) - bounded).detach()  # straight-through
        digits = (rounded + self.levels // 2).long()
        return rounded / (self.levels // 2), (digits * self.basis).sum(-1)

# %% [markdown]
# Check that every dimension takes exactly its number of levels, and that codes fill the range.

# %%
from omni.tokenizers.fsq import FSQ

fsq = FSQ((8, 5, 5, 5))
values, codes = fsq(torch.randn(20000, 4) * 3)
print("levels seen per dimension:", [len(values[:, d].unique()) for d in range(4)])
used = len(codes.unique())
print(f"codes from {codes.min()} to {codes.max()}, {used} of {fsq.codebook_size} used")

# %% [markdown]
# **Expected output**
#
# ```text
# levels seen per dimension: [8, 5, 5, 5]
# codes from 0 to 999, 886 of 1000 used
# ```
#
# All levels appear in every dimension. Not all 1,000 combinations appear here, because these random
# inputs are rarely extreme in several dimensions at once; a trained encoder spreads them out.

# %% [markdown]
# ## 5. Residual quantization: more detail with more codebooks
#
# One codebook of 1,024 entries keeps only 10 bits per vector. To keep more, **residual vector
# quantization (RVQ)** uses several codebooks in a row. The first quantizes the vector; the second
# quantizes what the first missed (the **residual**); and so on. Each extra codebook adds 10 bits
# and refines the result. Speech codecs such as EnCodec and Mimi use 8 to 32 of them.
#
# A model can also stop early: decoding only the first few codebooks gives a coarser result. This
# becomes `omni/tokenizers/rvq.py`.

# %% tags=["export=omni/tokenizers/rvq.py"]
import torch
import torch.nn as nn

from omni.tokenizers.vq import VectorQuantizer


class ResidualVQ(nn.Module):
    """Vector quantizers in a row: each one quantizes what the ones before it missed."""

    def __init__(self, n_codebooks, n_codes, dim):
        super().__init__()
        self.layers = nn.ModuleList(VectorQuantizer(n_codes, dim) for _ in range(n_codebooks))

    def forward(self, z, n_codebooks=None):
        """z (..., dim) -> (quantized z, codes (..., n_codebooks), commitment loss)."""
        residual, total, codes, loss = z, torch.zeros_like(z), [], 0.0
        for vq in self.layers[:n_codebooks]:
            _, code, commitment = vq(residual)
            entry = vq.codebook[code]
            total, residual = total + entry, residual - entry
            codes.append(code)
            loss = loss + commitment
        return z + (total - z).detach(), torch.stack(codes, dim=-1), loss

    def decode(self, codes):
        """(..., k) codes -> the sum of their entries in the first k codebooks."""
        return sum(self.layers[k].codebook[codes[..., k]] for k in range(codes.shape[-1]))

# %% [markdown]
# Fit 8 codebooks to random 16-dimensional vectors by repeated passes, then measure the error when
# decoding with the first 1, 2, 4 and 8 codebooks.

# %%
from omni.tokenizers.rvq import ResidualVQ

torch.manual_seed(0)
rvq = ResidualVQ(8, 64, 16)
data = torch.randn(4096, 16)
for _ in range(30):  # each pass moves every codebook toward its averages
    rvq(data)
rvq.eval()
for k in (1, 2, 4, 8):
    quantized, _, _ = rvq(data, k)
    print(f"{k} codebooks ({k * 6} bits): error {((quantized - data) ** 2).mean():.3f}")

# %% [markdown]
# **Expected output**
#
# ```text
# 1 codebooks (6 bits): error 0.658
# 2 codebooks (12 bits): error 0.440
# 4 codebooks (24 bits): error 0.205
# 8 codebooks (48 bits): error 0.049
# ```
#
# Each extra codebook removes a share of what is left. 8 codebooks of 64 entries cut the error
# thirteen-fold, where one codebook would need 2^48 entries to do the same.

# %% [markdown]
# ## 6. A neural speech codec from scratch
#
# A speech codec is a VQ autoencoder for waveforms. Four strided 1-D convolutions shrink 16,000
# samples per second by 4 × 4 × 8 × 10 = 1,280, to 12.5 frames per second. A residual quantizer
# turns each frame into codes, and transposed convolutions rebuild the waveform.
#
# Comparing waveforms sample by sample is a poor loss: the same sound shifted slightly in phase
# looks completely different. Codecs compare **spectrograms** at several window sizes instead, the
# **multi-scale short-time Fourier transform (STFT) loss**, on plain and on log magnitudes, so both loud and quiet parts count.
# The floor inside the logarithm matters: silence would otherwise give log(0). The loss goes into
# `omni/audio/losses.py`.

# %% tags=["export=omni/audio/losses.py"]
import torch


def multi_scale_stft_loss(pred, target, sizes=(256, 512, 1024), floor=1e-3):
    """Mean L1 distance of magnitude and log-magnitude spectrograms at several window sizes."""
    loss = 0.0
    for n in sizes:
        window = torch.hann_window(n, device=pred.device)
        mags = [torch.stft(x, n, n // 4, window=window, return_complex=True).abs()
                for x in (pred, target)]
        loss = loss + (mags[0] - mags[1]).abs().mean()
        loss = loss + ((mags[0] + floor).log() - (mags[1] + floor).log()).abs().mean()
    return loss / len(sizes)

# %% [markdown]
# The codec. Each encoder step doubles the channels (up to 128) while it shrinks time; the decoder
# mirrors it. A transposed convolution with kernel 2s, stride s and padding s / 2 grows a sequence
# exactly s times, so lengths that are multiples of 1,280 come back unchanged. This becomes
# `omni/tokenizers/codec_scratch.py`.

# %% tags=["export=omni/tokenizers/codec_scratch.py"]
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

# %% [markdown]
# Encoding returns the codes, one row per codebook; decoding turns codes back into sound. The
# forward pass trains it: reconstruction, spectral loss, and commitment.

# %% tags=["export=omni/tokenizers/codec_scratch.py"]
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

# %% [markdown]
# Training data: random crops of tone speech (or of a `transcripts.jsonl` corpus), cut to a fixed
# length that is a multiple of the hop. Fixed crops matter: batches padded with long silences make
# the log-spectrum term swing wildly and the codec stops learning.

# %% tags=["export=omni/tokenizers/codec_scratch.py"]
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

# %% [markdown]
# Train it, then score held-out clips: against silence, and with more and more codebooks.

# %%
from omni.audio.losses import multi_scale_stft_loss
from omni.tokenizers.codec_scratch import bitrate, train_codec

codec_cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs"])
if SMOKE:  # a quick run saves elsewhere, so Chapters 17 and 18 never pick up a half-trained codec
    codec_cfg.train.max_steps = codec_cfg.eval.every_steps = 20
    codec_cfg.run.name = "ch16-codec-quick"
start = time.perf_counter()
codec, crops, result = train_codec(codec_cfg)
held_out, _ = crops.get_batch("val", 16)
codec.eval()
with torch.no_grad():
    print(f"trained in {time.perf_counter() - start:.0f} s; silence scores "
          f"{multi_scale_stft_loss(torch.zeros_like(held_out), held_out):.2f}")
    for k in (1, 2, 4, 8):
        recon, _ = codec(held_out, n_codebooks=k)
        rate = bitrate(k, codec_cfg.codec.codebook_size, codec.frame_rate)
        print(f"{k} codebooks ({rate:5.0f} bits/s): spectral loss "
              f"{multi_scale_stft_loss(recon, held_out):.2f}")

# %% [markdown]
# **Expected output** (about 80 seconds)
#
# ```text
# step    100 | loss 1.387 | lr 0.0009412
# ...
# step    500 | loss 0.9237 | lr 0.0001 | val_loss 0.9518
# trained in 78 s; silence scores 4.52
# 1 codebooks (  100 bits/s): spectral loss 0.85
# 2 codebooks (  200 bits/s): spectral loss 0.86
# 4 codebooks (  400 bits/s): spectral loss 0.85
# 8 codebooks (  800 bits/s): spectral loss 0.86
# ```
#
# The codec learned: its spectra are five times closer to the originals than silence is. But look
# at the codebooks: the second to eighth add nothing yet. Section 5 showed that the quantizer can
# use them, so the limit is the decoder, which cannot yet render the extra detail after one minute
# of training. Real codecs train for days, and their extra codebooks then matter a lot. Measure
# where the limit is before you add capacity.

# %% [markdown]
# ## 7. Frame rate, bitrate and sequence length
#
# Every codec setting trades quality against how long the token sequence gets. A language model
# writing speech pays for **tokens per second**: frames per second × codebooks, unless it predicts
# all codebooks of a frame at once (Chapter 17 does). Compare some designs.

# %%
designs = [("this chapter", 12.5, 8, 1024), ("Mimi (Kyutai)", 12.5, 8, 2048),
           ("EnCodec 24 kHz", 75, 8, 1024), ("SpeechTokenizer", 50, 8, 1024),
           ("one codebook, 25 Hz", 25, 1, 4096)]
for name, rate, k, size in designs:
    kbps = bitrate(k, size, rate) / 1000
    print(f"{name:20s} {rate:5} frames/s x {k} codebooks: {kbps:4.1f} kbps,"
          f" {rate * k:5.0f} tokens/s, {rate * 60:5.0f} steps per minute")

# %% [markdown]
# **Expected output**
#
# ```text
# this chapter          12.5 frames/s x 8 codebooks:  1.0 kbps,   100 tokens/s,   750 steps per minute
# Mimi (Kyutai)         12.5 frames/s x 8 codebooks:  1.1 kbps,   100 tokens/s,   750 steps per minute
# EnCodec 24 kHz          75 frames/s x 8 codebooks:  6.0 kbps,   600 tokens/s,  4500 steps per minute
# SpeechTokenizer         50 frames/s x 8 codebooks:  4.0 kbps,   400 tokens/s,  3000 steps per minute
# one codebook, 25 Hz     25 frames/s x 1 codebooks:  0.3 kbps,    25 tokens/s,  1500 steps per minute
# ```
#
# Low frame rates win for language models: a minute of speech at 12.5 frames per second is 750
# steps, close to the length of its transcript. That is why recent speech models settled near it.

# %% [markdown]
# ## 8. Reusing a strong codec
#
# A codec good enough for natural speech trains for days on thousands of hours. The default
# capstone may reuse one.
#
# > **♻️ Reused component:** Mimi speech codec by Kyutai (license Creative Commons Attribution
# > 4.0, Hugging Face revision 89091b3e466e). It encodes 24 kHz speech into 12.5 frames per second with up to 32 codebooks of
# > 2,048 entries; the first codebook is trained to carry meaning. From-scratch alternative: the
# > codec from section 6, trained with `configs/full.toml` and saved as `ch16/rvq-codec`.
#
# Unlike the encoders in Chapters 13 and 14, Mimi is large and intricate: streaming convolutions,
# transformers inside the encoder and decoder, and split quantizers. So we load it through the
# reference implementation in Hugging Face `transformers`, the only place where this curriculum's
# library uses it. Install it with `uv sync --group reused`. This becomes
# `omni/tokenizers/reused_mimi.py`.

# %% tags=["export=omni/tokenizers/reused_mimi.py"]
import torch

REPO = "kyutai/mimi"
REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"  # a fixed version: reproducible results


class MimiCodec:
    """Kyutai's Mimi codec (24 kHz audio, 12.5 frames per second) behind encode and decode."""

    sample_rate, frame_rate = 24000, 12.5

    def __init__(self, model, n_codebooks=8):
        self.model, self.n_codebooks = model, n_codebooks

    @torch.no_grad()
    def encode(self, wav):
        """(B, samples) at 24 kHz -> codes (B, n_codebooks, frames)."""
        return self.model.encode(wav[:, None], num_quantizers=self.n_codebooks).audio_codes

    @torch.no_grad()
    def decode(self, codes):
        """(B, k, frames) codes -> (B, samples) waveform at 24 kHz."""
        return self.model.decode(codes).audio_values[:, 0]


def load_mimi(n_codebooks=8, revision=REVISION):
    """Download Mimi (about 380 MB, once) through transformers and wrap it."""
    try:
        from transformers import MimiModel
    except ImportError:
        message = "the reused Mimi codec needs transformers: uv sync --group reused"
        raise ImportError(message) from None
    return MimiCodec(MimiModel.from_pretrained(REPO, revision=revision).eval(), n_codebooks)

# %% [markdown]
# The download is large, so the chapter only shows what Mimi's settings cost; the tests encode and
# decode real audio with it when the network is available.

# %%
print(f"Mimi with 8 codebooks: {bitrate(8, 2048, 12.5):.0f} bits/s; "
      f"with 32: {bitrate(32, 2048, 12.5):.0f} bits/s")

# %% [markdown]
# **Expected output**
#
# ```text
# Mimi with 8 codebooks: 1100 bits/s; with 32: 4400 bits/s
# ```

# %% [markdown]
# ## 9. Stages and the whole chapter in one command
#
# Two stages wrap the training functions: `omni train vq` for the image tokenizer and
# `omni train codec` for the speech codec. They become `omni/train/stages/vq.py` and
# `omni/train/stages/codec.py`.

# %% tags=["export=omni/train/stages/vq.py"]
from omni.core.device import DEVICE
from omni.tokenizers.vq import train_vq_image


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train an image tokenizer (VQ-VAE) on shape scenes."""
    return train_vq_image(cfg, resume, hooks, device)[1]

# %% [markdown]
# The speech codec stage trains on `data.path`: synthetic tone speech, or a `transcripts.jsonl`
# corpus such as LibriSpeech.

# %% tags=["export=omni/train/stages/codec.py"]
from omni.core.device import DEVICE
from omni.tokenizers.codec_scratch import train_codec


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a speech codec from scratch: convolutions, residual quantizer, spectral loss."""
    return train_codec(cfg, resume, hooks, device)[2]

# %% [markdown]
# The function below trains a codec from a config and scores held-out clips with 1 to all
# codebooks. It goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Train a speech codec from a config and report spectral loss per number of codebooks."""
    import argparse

    import torch

    from omni.audio.losses import multi_scale_stft_loss
    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.tokenizers.codec_scratch import train_codec

    parser = argparse.ArgumentParser(description="Chapter 16: discrete tokenizers")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    codec, crops, result = train_codec(cfg, resume=resolve_resume(args.resume, cfg),
                                       device=args.device)
    clips, _ = crops.get_batch("val", 16, device=args.device)
    codec.eval()
    with torch.no_grad():
        silence = multi_scale_stft_loss(torch.zeros_like(clips), clips).item()
        scores = [multi_scale_stft_loss(codec(clips, n_codebooks=k)[0], clips).item()
                  for k in range(1, cfg.codec.n_codebooks + 1)]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f}; spectral loss: "
          f"silence {silence:.2f}, codec {scores[-1]:.2f} "
          f"(1 codebook {scores[0]:.2f}, all {cfg.codec.n_codebooks} {scores[-1]:.2f})")

# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch16-summary",
      f"train.max_steps={20 if SMOKE else 150}", "eval.every_steps=1000"])

# %% [markdown]
# **Expected output** (150 steps; the smoke config uses 500)
#
# ```text
# loss 3.17 -> 1.75; spectral loss: silence 4.52, codec 1.20 (1 codebook 1.24, all 8 1.20)
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Only a few codebook entries are used | Entries started far from the data, or died | Start entries from real inputs; restart entries that are rarely picked |
# | The codec's loss jumps around and stops falling | Long silences in the batches blow up the log-spectrum term | Train on fixed-length crops; keep a floor inside the logarithm |
# | Extra codebooks do not help | The decoder has not learned enough to use the detail | Train longer, or widen the decoder; check the quantizer's error in latent space |
# | Reconstructions are blurry or muffled | Only a spectral loss, no sharpness incentive | Add an adversarial loss (the full codecs do), after the spectral loss has converged |
# | A speech model's sequences are too long | High frame rate or many codebooks per step | Use 12.5 frames per second; predict all codebooks of a frame in one step |

# %% [markdown]
# ## Scale-up path
#
# - **A real image tokenizer:** `omni train vq --config configs/vq_image_full.toml` on real photos,
#   with a perceptual loss. Publishes `ch16/vq-image`.
# - **A real speech codec:** `omni train codec --config configs/full.toml` on LibriSpeech
#   `train-clean-100`, then add an adversarial loss. Publishes `ch16/rvq-codec`.
# - **Meaning in the first codebook:** distill a speech encoder's features into codebook 1 (bonus
#   01), as Mimi and SpeechTokenizer do, so a language model can plan speech by its first codes.

# %% [markdown]
# ## Recap
#
# - A media tokenizer is an autoencoder with a quantizer that snaps vectors to codebook entries.
# - The straight-through estimator passes gradients across the snap; averages and restarts keep
#   the codebook alive.
# - Finite scalar quantization rounds each dimension and needs no codebook at all.
# - Residual quantization stacks codebooks: each one encodes what the others missed.
# - A codec at 12.5 frames per second gives sequences short enough for a language model to write.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** compute the bitrate and sequence length of several codecs.
# 2. **Core:** measure codebook usage without restarts, and fix the dead codes.
# 3. **Stretch:** pull the first codebook toward a teacher's features (semantic distillation).
#
# ## Further reading
#
# - [Modality components](../../docs/resources.md#7-modality-components): EnCodec, Mimi and other
#   speech codecs.
# - [Unified generation](../../docs/resources.md#9-unified-understanding-and-generation-image-and-video-output):
#   image tokenizers for models that draw.
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): how
#   speech models use codec tokens.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
