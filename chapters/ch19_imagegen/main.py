# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 19: Generating images inside the model
#
# **In one sentence:** you will teach a model to draw pictures from captions, one token at a
# time like text, and all at once by flowing noise into an image.
#
# **Everyday analogy:** a mosaic artist places one tile after another, while a painter starts from
# a blurry wash and sharpens the whole canvas a little with every pass.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Caption] --> B[Language model]
#     B --> C[Image codes, one by one]
#     C --> D[Chapter 16's VQ decoder]
#     B --> E[Hidden states]
#     E --> F[Flow head: noise to latent]
#     F --> G[Tiny VAE decoder]
#     D --> H[Image]
#     G --> H
#     classDef text fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A text
#     class B,C,E,F model
#     class D,G,H out
# ```
#
# Omni models increasingly answer with pictures as well as words. Two designs dominate:
#
# - **Autoregressive (AR) over discrete tokens:** an image becomes a grid of codes (Chapter 16), and
#   the language model writes them one after another, like words. Chameleon and Emu3 work this way.
# - **A continuous head on the same backbone:** a small **variational autoencoder (VAE)** squeezes
#   the image into a few continuous numbers. A **flow-matching** head turns noise into those
#   numbers, guided by the language model's hidden states. Transfusion and `BAGEL` work this way.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | measure whether a picture matches its caption, train a tiny VAE, write flow matching and its sampler with guidance, generate image codes autoregressively, and compare the two per unit of compute |
# | **You need** | Chapter 16 (image codes), Chapter 13 (shape scenes) and Chapter 06 (the modern model) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 20 minutes on a laptop CPU. Full run: about 6 hours on one 24 GB GPU. |
# | **Tracks** | required for the single-GPU and scale-up tracks; optional on a laptop |

# %% [markdown]
# ## Setup
#
# We draw Chapter 13's shape scenes from their captions: "a red circle at the top left and a blue
# square at the bottom right". The scenes are 64 × 64 pixels, and a fresh one is made for every
# training example.

# %%
import os
import random
import time

import numpy as np
import torch

from omni.data.multimodal.image_text import make_scene

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
scene = make_scene(10**7)
print(scene["caption"], scene["image"].shape)

# %% [markdown]
# ## 1. Does the picture match the caption?
#
# Image quality is hard to score in general; papers use learned metrics such as the Fréchet
# inception distance. Our scenes make it easy to be exact. Each caption says which of the four cells holds a shape, and in what
# color. So we look at each cell of a generated image: if almost no pixel differs from the
# background, the cell is empty; otherwise its most common shape color is the cell's color.
# **Faithfulness** is the share of the four cells that match the caption.
#
# A real scene scores 100%. A blank image scores about 50%, because about half the cells of a
# caption are empty: that is the floor any generator must beat. This becomes
# `omni/imagegen/faithfulness.py`.

# %% tags=["export=omni/imagegen/faithfulness.py"]
import numpy as np

from omni.data.multimodal.image_text import CELLS, COLORS

NAMES = list(COLORS)
RGB = np.array([COLORS[n] for n in NAMES], dtype=float)


def cell_colors(pixels, min_share=0.04):
    """For each of the 4 cells: its main shape color, or None if (almost) empty."""
    image = np.asarray(pixels, dtype=float)
    half, out = image.shape[0] // 2, []
    for cell in range(4):
        y0, x0 = (cell // 2) * half, (cell % 2) * half
        block = image[y0:y0 + half, x0:x0 + half].reshape(-1, 3)
        ink = block[np.abs(block - 245).max(axis=1) > 60]  # pixels far from the background
        if len(ink) < min_share * len(block):
            out.append(None)
            continue
        nearest = ((ink[:, None, :] - RGB[None]) ** 2).sum(axis=-1).argmin(axis=1)
        out.append(NAMES[np.bincount(nearest, minlength=len(NAMES)).argmax()])
    return out


def wanted_colors(caption):
    """The color each cell should have according to a caption (None for empty cells)."""
    want = [None] * 4
    for part in caption.split(" and "):
        words = part.split()
        want[CELLS.index(" ".join(words[-2:]))] = words[1]
    return want


def faithfulness(pixels, caption):
    """Share of the 4 cells whose content matches the caption."""
    return sum(g == w for g, w in zip(cell_colors(pixels), wanted_colors(caption),
                                      strict=True)) / 4

# %% [markdown]
# Check the metric on real scenes and on a blank image.

# %%
from omni.imagegen.faithfulness import faithfulness

held_out = [make_scene(10**7 + i) for i in range(200)]
real = np.mean([faithfulness(s["image"], s["caption"]) for s in held_out])
blank = np.mean([faithfulness(np.full((64, 64, 3), 245), s["caption"]) for s in held_out])
print(f"real scenes: {real:.0%}; a blank image: {blank:.0%}")

# %% [markdown]
# ## 2. A tiny VAE: from 12,288 numbers to 256
#
# A 64 × 64 color image has 12,288 numbers: too many to generate directly in a small model. A
# **variational autoencoder** learns to compress it into an 8 × 8 grid of 4 numbers (256 in all)
# and back. The encoder outputs a mean and a spread for each latent number; training samples
# around the mean, and a small Kullback–Leibler (KL) penalty keeps the latents near a standard
# normal distribution. That makes them easy to reach from noise later. Unlike Chapter 16's vector-
# quantized autoencoder, nothing is rounded to a codebook: the latents stay continuous. This becomes
# `omni/imagegen/vae.py`.

# %% tags=["export=omni/imagegen/vae.py"]
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyVAE(nn.Module):
    """64 x 64 x 3 images <-> 8 x 8 x z latents (three halvings each way)."""

    def __init__(self, width=32, z=4, kl_weight=1e-3):
        super().__init__()
        self.kl_weight = kl_weight
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1), nn.SiLU(), nn.Conv2d(width, 2 * width, 4, 2, 1),
            nn.SiLU(), nn.Conv2d(2 * width, 2 * width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(2 * width, 2 * z, 1))
        self.decoder = nn.Sequential(
            nn.Conv2d(z, 2 * width, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(2 * width, 2 * width, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(2 * width, width, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(width, 3, 4, 2, 1), nn.Tanh())

    def encode(self, images):
        """(B, 3, 64, 64) -> (mean, log-variance), each (B, z, 8, 8)."""
        return self.encoder(images).chunk(2, dim=1)

    def decode(self, latents):
        """(B, z, 8, 8) -> (B, 3, 64, 64) in [-1, 1]."""
        return self.decoder(latents)

    def forward(self, images, targets=None):
        """Reconstruct from a sampled latent; loss = reconstruction + kl_weight * KL."""
        mean, logvar = self.encode(images)
        recon = self.decode(mean + torch.randn_like(mean) * (0.5 * logvar).exp())
        if targets is None:
            return recon, None
        kl = 0.5 * (mean ** 2 + logvar.exp() - 1 - logvar).mean()
        return recon, F.mse_loss(recon, targets) + self.kl_weight * kl

# %% [markdown]
# Train it with Chapter 05's loop on fresh scenes; Chapter 16's `SceneImages` makes the batches.

# %%
from omni.core.config import Config
from omni.imagegen.vae import TinyVAE
from omni.tokenizers.vq import SceneImages
from omni.train.loop import train

vae_cfg = Config()
vae_cfg.train.max_steps, vae_cfg.train.batch_size = (20 if SMOKE else 600), 32
vae_cfg.optim.lr, vae_cfg.optim.warmup_steps, vae_cfg.optim.weight_decay = 2e-3, 20, 0.0
vae_cfg.eval.every_steps, vae_cfg.eval.iters, vae_cfg.log.every_steps = 10**6, 1, 10**6
start = time.perf_counter()
vae = TinyVAE()
result = train(vae, SceneImages(64), vae_cfg)
vae.eval().requires_grad_(False)
print(f"trained in {time.perf_counter() - start:.0f} s; "
      f"reconstruction loss {result['final_loss']:.4f}")

# %% [markdown]
# ## 3. Flow matching, on two numbers first
#
# **Flow matching** learns to move samples of noise to samples of data. Pick a data point $x_1$ and
# a noise point $x_0$, and a time $t$ between 0 and 1. The straight line between them passes
# through $x_t = (1 - t)\,x_0 + t\,x_1$ with constant velocity $x_1 - x_0$. A network $v(x_t, t)$
# is trained to predict that velocity:
#
# $$\mathcal{L} = \lVert v(x_t, t) - (x_1 - x_0) \rVert^2$$
#
# To generate, start from noise and follow the predicted velocity in small steps
# (the **Euler method**): $x \leftarrow x + v(x, t)\,\Delta t$. Averaged over many lines, the learned velocity
# carries the whole noise distribution onto the data distribution. Here it is on a toy: four
# clusters in the plane. The functions become `omni/imagegen/sampler.py`.

# %% tags=["export=omni/imagegen/sampler.py"]
import torch
import torch.nn.functional as F


def flow_loss(velocity_fn, x1, cond=None):
    """Flow-matching loss for data x1 (B, ...): predict x1 - x0 at a random point of the line."""
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device)
    tt = t.view(-1, *[1] * (x1.dim() - 1))
    xt = (1 - tt) * x0 + tt * x1
    v = velocity_fn(xt, t) if cond is None else velocity_fn(xt, t, cond)
    return F.mse_loss(v, x1 - x0)


@torch.no_grad()
def euler_sample(velocity_fn, shape, steps=20, generator=None, device=None):
    """Follow the velocity from noise (t = 0) to data (t = 1) in equal steps, on `device`."""
    x = torch.randn(shape, generator=generator)  # a seeded CPU generator gives the same noise
    x = x.to(device) if device is not None else x
    for i in range(steps):
        t = torch.full((shape[0],), i / steps, device=x.device)
        x = x + velocity_fn(x, t) / steps
    return x

# %% [markdown]
# Four clusters at (±2, ±2). A small network learns the velocity in a few seconds; the samples
# should land near the four corners.

# %%
from omni.imagegen.sampler import euler_sample, flow_loss

corners = torch.tensor([[2.0, 2.0], [2.0, -2.0], [-2.0, 2.0], [-2.0, -2.0]])
net = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128),
                          torch.nn.SiLU(), torch.nn.Linear(128, 2))
toy_velocity = lambda x, t: net(torch.cat([x, t[:, None]], dim=1))  # noqa: E731
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(300 if SMOKE else 2000):
    data = corners[torch.randint(0, 4, (256,))] + 0.1 * torch.randn(256, 2)
    loss = flow_loss(toy_velocity, data)
    loss.backward()
    opt.step()
    opt.zero_grad()
gen = torch.Generator().manual_seed(0)
samples = euler_sample(toy_velocity, (1000, 2), steps=50, generator=gen)
distance = torch.cdist(samples, corners).min(dim=1).values
print(f"loss {loss:.3f}; {(distance < 0.5).float().mean():.0%} of samples within 0.5 of a corner")

# %% [markdown]
# ## 4. A flow head on the language model
#
# Now the data are the VAE's latents: 64 positions (the 8 × 8 grid) of 4 numbers each. The
# velocity network is a small transformer, the **flow head**. It reads three things:
#
# - the noisy latents, one token per grid position, plus a position embedding;
# - the time $t$, as sine and cosine features;
# - the caption, as the language model's hidden states: the same backbone that writes text.
#
# The caption's hidden states sit in front of the latent tokens, so every latent can attend to
# every word. Their average is also added to every latent token: a strong global signal that made
# the difference between ignoring the caption and following it in our tests. During training the
# caption is replaced by a learned "no caption" vector 10% of the time; section 5 uses that. This
# becomes `omni/imagegen/flow_head.py`.

# %% tags=["export=omni/imagegen/flow_head.py"]
import math
import random

import torch
import torch.nn as nn

from omni.core.device import DEVICE
from omni.imagegen.sampler import flow_loss


def hidden_states(lm, ids):
    """The language model's last hidden states (B, T, d): its forward pass without the head."""
    x = lm.tok_emb(ids)
    for block in lm.blocks:
        x = block(x)[0]
    return lm.norm(x)


def time_features(t, dim=64):
    """Sine and cosine features of times t (B,) in [0, 1]: (B, dim)."""
    freqs = torch.exp(-math.log(1000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    angles = 1000 * t[:, None] * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

# %% [markdown]
# The head itself: project the latents up, add position, time and the pooled caption, then run the
# transformer over caption states and latents together, and read the latents back out.

# %% tags=["export=omni/imagegen/flow_head.py"]


class FlowHead(nn.Module):
    """Predicts the velocity of noisy latents (B, N, z), given time and caption states (B, T, d)."""

    def __init__(self, d=128, z=4, n_latents=64, layers=4, heads=4):
        super().__init__()
        self.inp, self.out = nn.Linear(z, d), nn.Linear(d, z)
        self.pos = nn.Parameter(torch.randn(n_latents, d) * 0.02)
        self.time = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.pool, self.null = nn.Linear(d, d), nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, xt, t, cond):
        """Velocity (B, N, z) for latents xt at times t, attending to cond."""
        h = self.inp(xt) + self.pos + self.time(time_features(t))[:, None]
        h = h + self.pool(cond.mean(dim=1))[:, None]
        return self.out(self.body(torch.cat([cond, h], dim=1))[:, cond.shape[1]:])

# %% [markdown]
# `CaptionToImage` puts the backbone, the head and the frozen VAE together. Its loss can combine two
# jobs: flow matching on the latents, plus the language model's own next-token loss on the caption,
# with a weight. Transfusion trains this way, so one model keeps writing text while it learns to
# draw. Our backbone is tiny, though: with a text weight of 0.2, faithfulness fell from 100% to 40%
# in our tests, because two jobs fight over 128 numbers per token. So the smoke run uses weight 0;
# large backbones have room for both.

# %% tags=["export=omni/imagegen/flow_head.py"]


def combined_loss(lm_loss, image_loss, lm_weight=0.0):
    """The training loss of a model that writes text and draws: image loss + weight * LM loss."""
    return image_loss + lm_weight * lm_loss


class CaptionToImage(nn.Module):
    """A backbone, a flow head and a frozen VAE; forward returns (None, combined loss)."""

    def __init__(self, lm, head, vae, scale=1.0, drop_caption=0.1, lm_weight=0.0):
        super().__init__()
        self.lm, self.head, self.drop, self.lm_weight = lm, head, drop_caption, lm_weight
        self.vae = vae.eval().requires_grad_(False)  # saved with the model, never trained here
        self.register_buffer("scale", torch.tensor(float(scale)))  # the latents' spread

    def condition(self, ids, drop=None):
        """Caption states (B, T, d); rows where drop is True get the learned no-caption vector."""
        cond = hidden_states(self.lm, ids)
        if drop is None:
            return cond
        return torch.where(drop[:, None, None], self.head.null.expand_as(cond), cond)

    def forward(self, batch, targets=None):
        """batch: caption "input_ids" (B, T), "latents" (B, N, z); targets: caption labels."""
        drop = torch.rand(len(batch["input_ids"]), device=batch["latents"].device) < self.drop
        cond = self.condition(batch["input_ids"], drop)
        image = flow_loss(self.head, batch["latents"], cond)
        text = self.lm(batch["input_ids"], targets)[1] if targets is not None else image * 0
        return None, combined_loss(text, image, self.lm_weight)

# %% [markdown]
# The data: fresh scenes, their captions as token ids with next-token labels, and their latents
# from the frozen VAE. The latents are divided by their spread, measured once, so the flow sees
# numbers of about unit size, like its noise.

# %% tags=["export=omni/imagegen/flow_head.py"]


class CaptionedLatents:
    """Batches for CaptionToImage: ({"input_ids", "latents"}, caption labels)."""

    def __init__(self, tok, vae, scale=None, seed=0):
        from omni.data.multimodal.collate import to_images
        from omni.data.multimodal.image_text import make_scene
        self.tok, self.vae, self.to_images, self.make_scene = tok, vae, to_images, make_scene
        self.rng = random.Random(seed)
        self.scale = scale or self.latents([10**6 + i for i in range(256)], 1.0)[1].std().item()

    def latents(self, seeds, scale=None):
        """(scenes, latents (B, 64, z) divided by scale) for some scene seeds."""
        scenes = [self.make_scene(s) for s in seeds]
        device = next(self.vae.parameters()).device  # the VAE moves with the model it belongs to
        with torch.no_grad():
            mean = self.vae.encode(self.to_images([s["image"] for s in scenes], 64).to(device))[0]
        return scenes, mean.flatten(2).transpose(1, 2).cpu() / (scale or self.scale)

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Fresh scenes for training, a fixed set for validation."""
        seeds = ([self.rng.randrange(10**6) for _ in range(batch_size)] if split == "train"
                 else [10**6 + i for i in range(batch_size)])
        scenes, latents = self.latents(seeds)
        ids = [self.tok.encode(s["caption"]) for s in scenes]
        x = torch.full((len(ids), max(map(len, ids))), self.tok.special["<|pad|>"])
        for row, r in enumerate(ids):
            x[row, :len(r)] = torch.tensor(r)
        y = torch.where(x == self.tok.special["<|pad|>"], -100, x).roll(-1, dims=1)
        y[:, -1] = -100
        return {"input_ids": x.to(device), "latents": latents.to(device)}, y.to(device)

# %% [markdown]
# ## 5. Sampling with classifier-free guidance
#
# At generation time we ask the head twice at each step: once with the caption, once with the "no
# caption" vector. **Classifier-free guidance (CFG)** pushes the step further in the direction the
# caption adds:
#
# $$v = v_{\text{none}} + s\,(v_{\text{caption}} - v_{\text{none}})$$
#
# With $s = 1$ this is plain conditional sampling; larger $s$ follows the caption more strictly, at
# some cost in variety. Training with the caption dropped 10% of the time is what makes
# $v_{\text{none}}$ available.

# %% tags=["export=omni/imagegen/sampler.py"]


def guided(v_cond, v_none, scale):
    """Classifier-free guidance: v_none + scale * (v_cond - v_none)."""
    return v_none + scale * (v_cond - v_none)


@torch.no_grad()
def generate_images(model, ids, steps=20, cfg_scale=3.0, generator=None):
    """Caption ids (B, T) -> images (B, 64, 64, 3) uint8, with guided Euler sampling."""
    device = next(model.parameters()).device  # the captions go where the model is
    cond = model.condition(ids.to(device))
    none = model.head.null.expand_as(cond)
    shape = (len(ids), model.head.pos.shape[0], model.head.inp.in_features)

    def velocity(x, t):
        """Guided velocity at x, t."""
        return guided(model.head(x, t, cond), model.head(x, t, none), cfg_scale)

    latents = euler_sample(velocity, shape, steps, generator, device)
    side = int(shape[1] ** 0.5)
    images = model.vae.decode(latents.transpose(1, 2).reshape(len(ids), -1, side, side)
                              * model.scale)
    return ((images.permute(0, 2, 3, 1) + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()

# %% [markdown]
# Train it: a 2-layer, 128-wide language model as the backbone, a 4-layer flow head, captions
# tokenized by a small byte-pair tokenizer trained on caption text. Then draw 64 held-out captions
# with and without guidance, and score them.

# %%
from omni.data.multimodal.image_text import make_scene as scene_for
from omni.imagegen.flow_head import CaptionedLatents, CaptionToImage, FlowHead
from omni.imagegen.sampler import generate_images
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer

tok = BPETokenizer.train("\n".join(scene_for(10**7 + i)["caption"] for i in range(2000)), 300)
torch.manual_seed(0)
backbone = ModernGPT(ModernConfig(vocab_size=tok.vocab_size, seq_len=64, d_model=128, n_layers=2,
                                  n_heads=4))
data = CaptionedLatents(tok, vae)
flow_model = CaptionToImage(backbone, FlowHead(), vae, data.scale)
flow_cfg = Config()
flow_cfg.train.max_steps, flow_cfg.train.batch_size = (20 if SMOKE else 3000), 32
flow_cfg.optim.lr, flow_cfg.optim.warmup_steps, flow_cfg.optim.weight_decay = 1e-3, 20, 0.0
flow_cfg.optim.schedule = "constant"
flow_cfg.eval.every_steps, flow_cfg.eval.iters, flow_cfg.log.every_steps = 10**6, 1, 500
start = time.perf_counter()
flow_result = train(flow_model, data, flow_cfg)
flow_seconds = time.perf_counter() - start
tests = [scene_for(10**7 + 5000 + i) for i in range(16 if SMOKE else 64)]
ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(s["caption"])) for s in tests],
                                      batch_first=True, padding_value=tok.special["<|pad|>"])
flow_model.eval()
for scale in (1.0, 3.0):
    images = generate_images(flow_model, ids, cfg_scale=scale,
                             generator=torch.Generator().manual_seed(0))
    score = np.mean([faithfulness(im, s["caption"]) for im, s in zip(images, tests, strict=True)])
    print(f"guidance {scale}: faithfulness {score:.0%}")
print(f"trained in {flow_seconds:.0f} s")

# %% [markdown]
# ## 6. The other way: image codes, one at a time
#
# Chapter 16's vector-quantized autoencoder (VQ-VAE) turns a 64 × 64 scene into a 16 × 16 grid
# of codes from a codebook of 256.
# Lay a training example out as one sequence, `caption <|image|> code code code …`, and train an
# ordinary language model on it, with the loss on the codes only. The codes get their own token
# ids after the text vocabulary. To draw, give the caption and `<|image|>`, and sample 256 codes,
# allowing only code tokens, so every sample is a valid image. This becomes
# `omni/imagegen/ar_head.py`.

# %% tags=["export=omni/imagegen/ar_head.py"]
import random

import torch
import torch.nn.functional as F

from omni.core.device import DEVICE


class CaptionedCodes:
    """Batches for a code language model: caption, <|image|>, then the scene's VQ codes."""

    def __init__(self, tok, vq, seed=0):
        from omni.data.multimodal.collate import to_images
        from omni.data.multimodal.image_text import make_scene
        self.tok, self.vq, self.to_images, self.make_scene = tok, vq, to_images, make_scene
        self.rng, self.offset = random.Random(seed), tok.vocab_size  # code c is token offset + c

    def prompt(self, caption):
        """Token ids of a caption followed by <|image|>."""
        return self.tok.encode(caption) + [self.tok.special["<|image|>"]]

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """(ids, labels): captions left-padded to one length, then 256 codes; loss on codes only."""
        seeds = ([self.rng.randrange(10**6) for _ in range(batch_size)] if split == "train"
                 else [10**6 + i for i in range(batch_size)])
        scenes = [self.make_scene(s) for s in seeds]
        images = self.to_images([s["image"] for s in scenes], 64)
        with torch.no_grad():  # encode where the VQ is (it moves with the model it belongs to)
            codes = self.vq.encode(images.to(next(self.vq.parameters()).device))[1].cpu()
        codes = codes.flatten(1) + self.offset
        prompts = [self.prompt(s["caption"]) for s in scenes]
        width = max(map(len, prompts))
        ids = torch.full((batch_size, width + codes.shape[1]), self.tok.special["<|pad|>"])
        labels = torch.full_like(ids, -100)
        for row, p in enumerate(prompts):
            ids[row, width - len(p):width], ids[row, width:] = torch.tensor(p), codes[row]
            labels[row, width - 1:-1] = codes[row]  # position t predicts token t + 1
        return ids[:, :-1].to(device), labels[:, :-1].to(device)

# %% [markdown]
# Generation reads each new code once, with Chapter 06's key-value cache, and masks every token
# that is not a code.

# %% tags=["export=omni/imagegen/ar_head.py"]


@torch.no_grad()
def generate_codes(lm, prompt, n_codes, offset, codebook, temperature=1.0, generator=None):
    """Sample n_codes VQ indices (0 .. codebook - 1) after a prompt (token ids)."""
    device = next(lm.parameters()).device
    cache, codes = lm.new_cache(), []
    logits = lm(torch.tensor([prompt], device=device), cache=cache)[0]
    for _ in range(n_codes):
        scores = logits[0, -1, offset:offset + codebook] / max(temperature, 1e-6)
        if generator is not None:  # a seeded generator: sample on its device (usually the CPU)
            scores = scores.to(generator.device)
        code = (int(scores.argmax()) if temperature == 0 else
                int(torch.multinomial(F.softmax(scores, -1), 1, generator=generator)))
        codes.append(code)
        logits = lm(torch.tensor([[code + offset]], device=device), cache=cache)[0]
    return codes


def codes_to_images(vq, codes):
    """Lists of 256 codes -> images (B, 64, 64, 3) uint8, through Chapter 16's decoder."""
    side = int(len(codes[0]) ** 0.5)
    grid = torch.tensor(codes, device=next(vq.parameters()).device)  # decode where the VQ is
    with torch.no_grad():
        images = vq.decode(grid.view(-1, side, side))
    return ((images.permute(0, 2, 3, 1) + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()

# %% [markdown]
# Train it. The codes come from Chapter 16's VQ-VAE: we load the one that Chapter 16 saved, or
# train one now (about a minute).

# %%
from omni.core.checkpoint import find_checkpoint, load_checkpoint
from omni.core.config import load_config
from omni.imagegen.ar_head import CaptionedCodes, codes_to_images, generate_codes
from omni.tokenizers.vq import ImageVQVAE, train_vq_image

vq_cfg = load_config("../ch16_tokenizers_vq_codec/configs/vq_smoke.toml",
                     ["run.out_dir=../../runs"])
saved = find_checkpoint("../../runs/ch16-vq-smoke/checkpoints/last")
if saved:
    vq = ImageVQVAE(vq_cfg.codec.codebook_size, vq_cfg.codec.dim, vq_cfg.codec.width)
    load_checkpoint(saved, vq, restore_rng=False)
else:
    if SMOKE:  # a quick run saves apart from the real one
        vq_cfg.train.max_steps, vq_cfg.eval.every_steps, vq_cfg.run.name = 20, 20, "ch16-vq-quick"
    vq = train_vq_image(vq_cfg)[0]
vq.eval().requires_grad_(False)
codebook = vq_cfg.codec.codebook_size
torch.manual_seed(0)
code_lm = ModernGPT(ModernConfig(vocab_size=tok.vocab_size + codebook, seq_len=320, d_model=128,
                                 n_layers=4, n_heads=4))
code_data = CaptionedCodes(tok, vq)
ar_cfg = Config()
ar_cfg.train.max_steps, ar_cfg.train.batch_size = (10 if SMOKE else 1000), 16
ar_cfg.optim.lr, ar_cfg.optim.warmup_steps, ar_cfg.optim.weight_decay = 2e-3, 50, 0.0
ar_cfg.eval.every_steps, ar_cfg.eval.iters, ar_cfg.log.every_steps = 10**6, 1, 250
start = time.perf_counter()
ar_result = train(code_lm, code_data, ar_cfg)
ar_seconds = time.perf_counter() - start
code_lm.eval()
gen = torch.Generator().manual_seed(0)
codes = [generate_codes(code_lm, code_data.prompt(s["caption"]), 256, code_data.offset, codebook,
                        temperature=0.7, generator=gen) for s in tests]
ar_score = np.mean([faithfulness(im, s["caption"])
                    for im, s in zip(codes_to_images(vq, codes), tests, strict=True)])
print(f"trained in {ar_seconds:.0f} s; faithfulness {ar_score:.0%}")

# %% [markdown]
# ## 7. Which is better per unit of compute?
#
# A fair comparison counts compute, not steps. Training a transformer costs about 6 floating-point
# operations per parameter per token it reads. The flow model reads a caption and 64 latents per
# example; the code model reads a caption and 256 codes. Drawing costs differ too: the flow head
# runs 20 steps, twice each for guidance, over all 64 positions at once; the code model runs 256
# steps, one code each.

# %% tags=["export=omni/imagegen/sampler.py"]


def training_flops(params, tokens_per_example, examples):
    """About 6 floating-point operations per parameter per token read."""
    return 6 * params * tokens_per_example * examples

# %% [markdown]
# Put the two runs side by side.

# %%
from omni.imagegen.sampler import training_flops

n_params = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
caption_len = float(np.mean([len(tok.encode(s["caption"])) for s in tests]))
rows = [("flow head + VAE", n_params(flow_model.lm) + n_params(flow_model.head),
         caption_len + 64, flow_cfg, flow_seconds,
         score),
        ("codes, one at a time", n_params(code_lm), caption_len + 257, ar_cfg, ar_seconds,
         ar_score)]
for name, params, length, run, seconds, quality in rows:
    flops = training_flops(params, length, run.train.max_steps * run.train.batch_size)
    print(f"{name:<22} {params / 1e6:4.1f}M parameters, {flops:.1e} training FLOPs, "
          f"{seconds:4.0f} s: faithfulness {quality:.0%}")

# %% [markdown]
# Read the numbers with their costs. The code model reads four times more tokens per image, and
# draws in 256 sequential steps instead of 20 parallel ones; the flow model needs a VAE first. Real
# systems see the same trade: discrete tokens are simple and share the language model's loss and
# vocabulary, while continuous heads draw in fewer steps and scale to large images.

# %% [markdown]
# ## 8. The stage, and the whole chapter
#
# `train_imagegen` runs the flow design from a config: train the VAE, measure the latents' spread,
# then train backbone and head together with Chapter 05's loop. The `[imagegen]` section sets the
# latent channels, the sampling steps and the guidance scale; `train.init_from` can start the
# backbone from an earlier language model. The stage `omni train imagegen` wraps it.

# %% tags=["export=omni/imagegen/flow_head.py"]


def train_imagegen(cfg, resume=None, hooks=None, device=DEVICE):
    """VAE, then backbone + flow head, from a config; returns (model, tokenizer, summary)."""
    import copy

    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.data.multimodal.image_text import make_scene
    from omni.imagegen.vae import TinyVAE
    from omni.nn.modern.model import ModernConfig, ModernGPT
    from omni.tokenizers.bpe import BPETokenizer
    from omni.tokenizers.vq import SceneImages
    from omni.train.loop import train

    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    if cfg.train.init_from:  # start the backbone from an earlier language model
        from omni.train.sft import load_base
        lm, tok = load_base(cfg, device)
    else:
        captions = "\n".join(make_scene(10**7 + i)["caption"] for i in range(2000))
        tok = BPETokenizer.train(captions, cfg.model.vocab_size)
        cfg.model.vocab_size = tok.vocab_size
        lm = ModernGPT(ModernConfig.from_config(cfg))
    vae = TinyVAE(z=cfg.imagegen.latent_channels)
    vae_cfg = copy.deepcopy(cfg)  # the VAE trains first, for a fifth of the steps
    vae_cfg.train.max_steps, vae_cfg.optim.lr = max(1, cfg.train.max_steps // 5), 2e-3
    train(vae, SceneImages(cfg.imagegen.image_size), vae_cfg, hooks, None, None, device)
    data = CaptionedLatents(tok, vae, seed=cfg.run.seed)
    model = CaptionToImage(lm, FlowHead(cfg.model.d_model, cfg.imagegen.latent_channels), vae,
                           data.scale)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    tok.save(run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, summary

# %% [markdown]
# The stage wraps it, so `omni train imagegen --config ...` runs it.

# %% tags=["export=omni/train/stages/imagegen.py"]
from omni.core.device import DEVICE
from omni.imagegen.flow_head import train_imagegen


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a caption-to-image model (VAE + backbone + flow head) from a config."""
    return train_imagegen(cfg, resume=resume, hooks=hooks, device=device)[2]

# %% [markdown]
# The function below trains from a config and reports faithfulness without and with guidance. It
# goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Train the flow design from a config; report faithfulness on 64 held-out captions."""
    import argparse

    import numpy as np
    import torch

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.data.multimodal.image_text import make_scene
    from omni.imagegen.faithfulness import faithfulness
    from omni.imagegen.flow_head import train_imagegen
    from omni.imagegen.sampler import generate_images

    parser = argparse.ArgumentParser(description="Chapter 19: generating images")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, tok, _ = train_imagegen(cfg, resume=resolve_resume(args.resume, cfg))
    tests = [make_scene(10**7 + 5000 + i) for i in range(64)]
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(s["caption"])) for s in tests],
                                          batch_first=True, padding_value=tok.special["<|pad|>"])
    model.eval()
    scores = []
    for scale in (1.0, cfg.imagegen.cfg_scale):
        images = generate_images(model, ids, cfg.imagegen.sampling_steps, scale,
                                 torch.Generator().manual_seed(0))
        scores.append(np.mean([faithfulness(im, s["caption"])
                               for im, s in zip(images, tests, strict=True)]))
    print(f"faithfulness: guidance 1.0 {scores[0]:.0%}, guidance {cfg.imagegen.cfg_scale:g} "
          f"{scores[1]:.0%} (a blank image: about 50%)")

# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch19-summary",
      f"train.max_steps={10 if SMOKE else 1500}", "eval.every_steps=10000"])

# %% [markdown]
# **Expected output** (500 steps; the smoke config's 3,000 do much better)
#
# ```text
# faithfulness: guidance 1.0 55%, guidance 3 60% (a blank image: about 50%)
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Nice-looking images that ignore the caption | Conditioning too weak | Add a pooled caption signal to every latent token; train longer; use guidance |
# | Faithfulness below a blank image's | The backbone's caption states carry too little | Use Chapter 06's RMSNorm and SwiGLU: with LayerNorm and GELU, our smoke run scored 39%, not 98% |
# | Adding the text loss ruins the images | A small backbone cannot serve both jobs | Lower its weight, or grow the backbone |
# | Guidance makes images worse | The no-caption vector was never trained | Drop the caption 10% of the time in training |
# | Blurry images from a good flow | The VAE loses detail | Train the VAE longer, or give it more latent channels |
# | Latents far from noise, sampling unstable | Latents not scaled | Divide by their spread before training the flow |
# | Code model draws invalid images | Sampled a text token where a code belongs | Mask everything but code tokens while drawing |
# | Faithfulness hides problems | One number per image | Look at samples every time you change something |

# %% [markdown]
# ## Scale-up path
#
# - **Real images:** a pretrained or larger VAE (8 to 16 latent channels at 1/8 resolution) and an
#   open image-caption set (`configs/full.toml`), scored with learned image-text similarity
#   metrics.
# - **One model for everything:** train the flow head on the omni Thinker of Chapter 20, as `BAGEL`
#   does; Chapter 24's `imagegen` add-on runs it after the main stages.
# - **Faster sampling:** fewer, better steps with higher-order samplers or distillation.

# %% [markdown]
# ## Recap
#
# - Faithfulness checks each cell of a generated scene against its caption; blank images score 50%.
# - A VAE compresses images into a few continuous latents that are easy to generate.
# - Flow matching learns the velocity along straight lines from noise to data; Euler steps
#   follow it.
# - Classifier-free guidance extrapolates from "no caption" toward "this caption".
# - Codes one at a time reuse the language model unchanged, but cost more per good image.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** trace the path of one sample from noise to data.
# 2. **Core:** measure how faithfulness changes with the number of sampling steps.
# 3. **Stretch:** edit an image: start from a real scene's latents, part-noised, and flow toward a
#    new caption.
#
# ## Further reading
#
# - [Unified understanding and generation](../../docs/resources.md#9-unified-understanding-and-generation-image-and-video-output):
#   Transfusion, `BAGEL`, Chameleon, Janus and other designs.
# - [Modality components](../../docs/resources.md#7-modality-components): image tokenizers and
#   autoencoders.
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): which
#   omni models draw, and how.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
