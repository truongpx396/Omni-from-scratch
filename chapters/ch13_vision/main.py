# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 13: Vision — images as tokens
#
# **In one sentence:** you will cut images into patches, turn each patch into a vector the language
# model can read, and teach the model to answer questions about pictures.
#
# **Everyday analogy:** a language model reads only words. So we hand it a translator that turns
# each piece of a picture into "words" in the model's own vocabulary of vectors.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Image] --> B[Patches]
#     B --> C[Vision encoder]
#     C --> D[Token compression]
#     D --> E[Projector]
#     E --> F[Language model]
#     G[Question] --> F
#     F --> H[Answer]
#     classDef media fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,B,G media
#     class C,D,E,F model
#     class H out
# ```
#
# A **vision-language model (VLM)** has three parts. An **encoder** turns an image into vectors. A
# small **projector** maps them into the language model's space. The **language model** reads them
# like words and writes an answer. Most open models, such as LLaVA, SmolVLM and Qwen's vision
# models, follow this recipe.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | turn pixels into patches, build a Vision Transformer, compress visual tokens, connect an encoder to a language model, and train a tiny model to answer questions about images |
# | **You need** | Chapter 06 (the modern model) and Chapter 05 (the training loop) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 3 minutes on a laptop CPU. Full run: about 6 hours on one 24 GB GPU. |
# | **Tracks** | required for every track except the practitioner fast path |

# %% [markdown]
# ## Setup
#
# Our pictures are small synthetic scenes: colored shapes on a 2 × 2 grid. A tiny model can learn
# them on a laptop, so you will see real learning, not memorization. The bundled samples are 50
# such images with captions and questions.

# %%
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
SAMPLES = Path("../../data/samples/images")
records = [json.loads(line) for line in (SAMPLES / "annotations.jsonl").read_text().splitlines()]
print(len(records), "images. First:", records[0]["caption"])
print("questions:", [(qa["q"], qa["a"]) for qa in records[0]["qa"][:3]])

# %% [markdown]
# **Expected output**
#
# ```text
# 50 images. First: a yellow square at the bottom right and a blue square at the top left
# questions: [('how many shapes are there?', 'two'), ('what shape is at the bottom right?', 'square'), ('is there a green square?', 'no')]
# ```

# %% [markdown]
# ## 1. An image is a grid of numbers
#
# A color image is a grid of pixels. Each pixel has three numbers, for red, green and blue, from 0
# to 255. So a 64 × 64 image is an array of shape (64, 64, 3): 12,288 numbers.
#
# Our images are stored as Portable Network Graphics (PNG) files. PNG compresses the rows with
# zlib, after a small per-row "filter" that stores differences to neighbors. Reading it needs only
# Python's zlib and a few lines; we use Pillow instead when it is installed. This becomes
# `omni/data/multimodal/image_text.py`.

# %% tags=["export=omni/data/multimodal/image_text.py"]
import json
import random
import struct
import zlib
from pathlib import Path

import numpy as np


def write_png(path, pixels):
    """Save a (H, W, 3) uint8 array as an 8-bit RGB PNG file."""
    h, w, _ = pixels.shape
    raw = b"".join(b"\0" + pixels[y].tobytes() for y in range(h))  # filter 0 (none) per row

    def chunk(kind, data):
        """One PNG chunk: length, type, data, checksum."""
        checksum = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + checksum

    head = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8 bits, color type 2 (RGB)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
                           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

# %% [markdown]
# Reading undoes the steps: join the data chunks, decompress, then undo each row's filter. The five
# filters predict a byte from its left, upper or upper-left neighbor; the file stores the
# difference.

# %% tags=["export=omni/data/multimodal/image_text.py"]
def read_png(path):
    """Load an image as a (H, W, 3) uint8 array (Pillow if installed, else plain RGB PNG)."""
    try:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))
    except ImportError:
        pass
    data = Path(path).read_bytes()
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(data):
        (size,), kind = struct.unpack(">I", data[pos:pos + 4]), data[pos + 4:pos + 8]
        body, pos = data[pos + 8:pos + 8 + size], pos + 12 + size
        if kind == b"IHDR":
            w, h, depth, color = struct.unpack(">IIBB", body[:10])
            assert (depth, color) == (8, 2), "only 8-bit RGB without Pillow"
        idat += body if kind == b"IDAT" else b""
    rows, stride = zlib.decompress(idat), w * 3
    out = np.zeros((h, stride), dtype=np.int32)
    for y in range(h):
        start = y * (stride + 1)  # each row: one filter byte, then the pixel bytes
        line = np.frombuffer(rows, np.uint8, stride, start + 1).astype(np.int32)
        out[y] = unfilter(rows[start], line, out[y - 1] if y else np.zeros(stride, np.int32))
    return out.astype(np.uint8).reshape(h, w, 3)

# %% [markdown]
# Undoing a filter adds back the prediction. "Left" and "up" are easy; the Paeth filter picks
# whichever of the left, upper and upper-left bytes is closest to left + up − upper-left.

# %% tags=["export=omni/data/multimodal/image_text.py"]
def unfilter(kind, line, up, bpp=3):
    """Undo one PNG row filter: 0 none, 1 left, 2 up, 3 average, 4 Paeth."""
    if kind in (0, 2):
        return line if kind == 0 else (line + up) % 256
    out = line.copy()
    for i in range(len(line)):
        left, corner = (out[i - bpp], up[i - bpp]) if i >= bpp else (0, 0)
        if kind == 1:
            guess = left
        elif kind == 3:
            guess = (left + up[i]) // 2
        else:  # Paeth: whichever neighbor is closest to left + up - corner
            p = left + up[i] - corner
            guess = min((abs(p - left), 0, left), (abs(p - up[i]), 1, up[i]),
                        (abs(p - corner), 2, corner))[2]
        out[i] = (line[i] + guess) % 256
    return out

# %% [markdown]
# Now the scenes. Each has one to three shapes in different cells of a 2 × 2 grid. The caption
# lists them, and the questions can be answered from the picture alone: how many, which color,
# what is where, and whether something is there.

# %% tags=["export=omni/data/multimodal/image_text.py"]
COLORS = {"red": (220, 40, 40), "green": (40, 170, 60), "blue": (40, 80, 220),
          "yellow": (235, 200, 30)}
SHAPES = ("circle", "square", "triangle")
CELLS = ("top left", "top right", "bottom left", "bottom right")
NUMBERS = ("zero", "one", "two", "three")


def draw(pixels, shape, color, cell):
    """Paint one shape into one cell of the 2 x 2 grid."""
    half = pixels.shape[0] // 2
    yy, xx = np.mgrid[0:half, 0:half]
    c, r = (half - 1) / 2, half * 0.35
    if shape == "circle":
        mask = (yy - c) ** 2 + (xx - c) ** 2 <= r * r
    elif shape == "square":
        mask = (abs(yy - c) <= 0.85 * r) & (abs(xx - c) <= 0.85 * r)
    else:  # a triangle pointing up
        mask = (yy >= c - r) & (yy <= c + r) & (abs(xx - c) <= (yy - c + r) / 2)
    y0, x0 = (cell // 2) * half, (cell % 2) * half
    pixels[y0:y0 + half, x0:x0 + half][mask] = COLORS[color]


def make_scene(seed, size=64):
    """A scene of 1 to 3 shapes: {"image": (size, size, 3) uint8, "caption": str, "qa": [...]}."""
    rng = random.Random(seed)
    pixels = np.full((size, size, 3), 245, dtype=np.uint8)
    items = [(rng.choice(SHAPES), rng.choice(list(COLORS)), cell)
             for cell in rng.sample(range(4), rng.randint(1, 3))]
    for shape, color, cell in items:
        draw(pixels, shape, color, cell)
    caption = " and ".join(f"a {color} {shape} at the {CELLS[cell]}"
                           for shape, color, cell in items)
    return {"image": pixels, "caption": caption, "qa": questions(items, rng)}

# %% [markdown]
# The questions come from the list of shapes, so every answer is correct by construction.

# %% tags=["export=omni/data/multimodal/image_text.py"]
def questions(items, rng):
    """Questions that the image alone decides: counting, colors, places and existence."""
    qa = [{"q": "how many shapes are there?", "a": NUMBERS[len(items)]}]
    kinds = [shape for shape, _, _ in items]
    qa += [{"q": f"what color is the {shape}?", "a": color}
           for shape, color, _ in items if kinds.count(shape) == 1]
    at, cell = {c: shape for shape, _, c in items}, rng.randrange(4)
    qa.append({"q": f"what shape is at the {CELLS[cell]}?", "a": at.get(cell, "nothing")})
    shape, color = rng.choice(SHAPES), rng.choice(list(COLORS))
    present = any(s == shape and c == color for s, c, _ in items)
    qa.append({"q": f"is there a {color} {shape}?", "a": "yes" if present else "no"})
    return qa


def load_records(path):
    """Records from an annotations.jsonl file; image paths are relative to that file."""
    path, records = Path(path), []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        record["image"] = read_png(path.parent / record["image"])
        records.append(record)
    return records

# %% [markdown]
# Read the first sample back, check it against the generator, and look at it in a coarse text view:
# one character for each 4 × 4 block of pixels.

# %%
from omni.data.multimodal.image_text import COLORS, load_records, make_scene, read_png

pixels = read_png(SAMPLES / "000.png")
print(pixels.shape, pixels.dtype, "same as the generator:",
      np.array_equal(pixels, make_scene(0)["image"]))
letters = {tuple(rgb): name[0].upper() for name, rgb in COLORS.items()}
for row in pixels[::4, ::4]:
    print("".join(letters.get(tuple(p), ".") for p in row))

# %% [markdown]
# **Expected output** (the first 8 of 16 rows)
#
# ```text
# (64, 64, 3) uint8 same as the generator: True
# ................
# ................
# ..BBBBB.........
# ..BBBBB.........
# ..BBBBB.........
# ..BBBBB.........
# ..BBBBB.........
# ................
# ```

# %% [markdown]
# ## 2. Pixels to patches
#
# A transformer reads a sequence of vectors. Feeding it 4,096 pixels one by one would be slow, and
# single pixels mean little. So we cut the image into square **patches**, say 8 × 8 pixels, and
# flatten each patch into one row of numbers. A 64 × 64 image becomes 8 × 8 = 64 patches of
# 8 × 8 × 3 = 192 numbers each, read left to right, top to bottom.
#
# **By hand:** a 4 × 4 image with patches of 2 × 2 has 4 patches. Patch 0 holds the pixels at rows
# 0 to 1 and columns 0 to 1; patch 1 holds rows 0 to 1, columns 2 to 3. This becomes
# `omni/vision/patch.py`.

# %% tags=["export=omni/vision/patch.py"]
import math


def patchify(images, patch):
    """(B, C, H, W) images -> (B, N, patch * patch * C): patches left to right, top to bottom."""
    B, C, H, W = images.shape
    assert H % patch == 0 and W % patch == 0, "image sides must be multiples of the patch size"
    x = images.reshape(B, C, H // patch, patch, W // patch, patch)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // patch) * (W // patch), patch * patch * C)


def unpatchify(patches, patch, height, width, channels=3):
    """The exact inverse of patchify: (B, N, patch * patch * C) -> (B, C, H, W)."""
    B = patches.shape[0]
    x = patches.reshape(B, height // patch, width // patch, patch, patch, channels)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(B, channels, height, width)

# %% [markdown]
# Check the hand example on a 4 × 4 image whose pixels count up, then the round trip on a real
# image.

# %%
from omni.vision.patch import patchify, unpatchify

tiny = torch.arange(16.0).reshape(1, 1, 4, 4)
print(patchify(tiny, 2)[0].tolist())
image = torch.from_numpy(pixels).permute(2, 0, 1)[None].float()
patches = patchify(image, 8)
print(patches.shape, "round trip exact:", torch.equal(unpatchify(patches, 8, 64, 64), image))

# %% [markdown]
# **Expected output**
#
# ```text
# [[0.0, 1.0, 4.0, 5.0], [2.0, 3.0, 6.0, 7.0], [8.0, 9.0, 12.0, 13.0], [10.0, 11.0, 14.0, 15.0]]
# torch.Size([1, 64, 192]) round trip exact: True
# ```

# %% [markdown]
# ## 3. A Vision Transformer from scratch
#
# A **Vision Transformer (ViT)** is the transformer from Chapter 04, with three changes:
#
# - each patch goes through one linear layer instead of an embedding lookup;
# - attention has *no causal mask*: every patch may look at every other patch, because an image
#   has no "future";
# - an extra learned vector, the **classification (CLS) token**, sits in front. It gathers a
#   summary of the whole image.
#
# Positions are learned vectors, one per patch, as in Chapter 04. We reuse Chapter 03's attention,
# which takes `causal=False`. This becomes `omni/vision/vit.py`.

# %% tags=["export=omni/vision/vit.py"]
import torch
import torch.nn as nn

from omni.nn.attention import MultiHeadAttention
from omni.vision.patch import patchify


class ViTBlock(nn.Module):
    """Pre-norm transformer block whose attention sees every patch (no causal mask)."""

    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = MultiHeadAttention(width, heads, causal=False, fused=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, x):
        """Attention, then the feed-forward block, each added back to x."""
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

# %% [markdown]
# The encoder itself. Images come in scaled to the range −1 to 1. The output has one vector for the
# classification token, then one per patch. A language model will read only the patch vectors.

# %% tags=["export=omni/vision/vit.py"]
class ViT(nn.Module):
    """Vision Transformer: patches -> vectors, with a classification token and learned positions."""

    def __init__(self, image_size=64, patch_size=8, width=64, layers=2, heads=2, channels=3):
        super().__init__()
        self.patch, self.width, self.grid = patch_size, width, image_size // patch_size
        self.embed = nn.Linear(patch_size * patch_size * channels, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.pos = nn.Parameter(torch.randn(1, 1 + self.grid ** 2, width) * 0.02)
        self.blocks = nn.ModuleList(ViTBlock(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def forward(self, images):
        """(B, 3, H, W) in [-1, 1] -> (B, 1 + N, width): the classification vector, then patches."""
        x = self.embed(patchify(images, self.patch))
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def patch_features(self, images):
        """Only the patch vectors (B, N, width), in grid order: what a language model reads."""
        return self(images)[:, 1:]


def pool(features, how="cls"):
    """One vector per image: the classification vector, or the mean of the patch vectors."""
    return features[:, 0] if how == "cls" else features[:, 1:].mean(dim=1)

# %% [markdown]
# Run a tiny one on a batch of two scenes.

# %%
from omni.vision.vit import ViT, pool


def to_images(batch_pixels):
    """(B, H, W, 3) uint8 -> (B, 3, H, W) floats in [-1, 1]."""
    x = torch.as_tensor(np.stack(batch_pixels)).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1


vit = ViT(image_size=64, patch_size=8, width=64, layers=2, heads=2)
features = vit(to_images([make_scene(0)["image"], make_scene(1)["image"]]))
print(features.shape, pool(features, "cls").shape, pool(features, "mean").shape)
print(f"{sum(p.numel() for p in vit.parameters()):,} parameters")

# %% [markdown]
# **Expected output**
#
# ```text
# torch.Size([2, 65, 64]) torch.Size([2, 64]) torch.Size([2, 64])
# 116,672 parameters
# ```

# %% [markdown]
# ## 4. Fewer, richer visual tokens
#
# Every visual token costs the language model as much as a word. A 224 × 224 image with 16 × 16
# patches gives 196 tokens; at 448 × 448 it is 784. Long contexts get expensive fast.
#
# **Pixel shuffle** merges each 2 × 2 block of neighboring patch vectors into one vector, four
# times as wide. The token count drops by 4, and no information is thrown away: the projector
# decides what to keep. SmolVLM and InternVL use this trick. This becomes `omni/vision/compress.py`.

# %% tags=["export=omni/vision/compress.py"]
import math


def pixel_shuffle(x, factor=2):
    """(B, g * g, C) grid tokens -> (B, (g / f)^2, C * f^2): each f x f block becomes one token."""
    B, N, C = x.shape
    g = math.isqrt(N)
    assert g * g == N and g % factor == 0, "needs a square grid whose side divides by factor"
    x = x.view(B, g // factor, factor, g // factor, factor, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, (g // factor) ** 2, C * factor * factor)

# %% [markdown]
# The **projector** maps encoder vectors to the language model's width. A two-layer
# multi-layer perceptron (MLP) is the usual choice: big enough to translate, small enough to train
# quickly. This becomes `omni/vision/projector.py`.

# %% tags=["export=omni/vision/projector.py"]
import torch.nn as nn


def make_projector(kind, d_in, d_out):
    """Map d_in-wide encoder vectors to d_out: 'mlp2' (Linear, GELU, Linear) or 'linear'."""
    if kind == "linear":
        return nn.Linear(d_in, d_out)
    if kind == "mlp2":
        return nn.Sequential(nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))
    raise ValueError(f"unknown projector {kind!r}: use 'mlp2' or 'linear'")

# %% [markdown]
# How many tokens does one image cost? And how do you handle a big or wide image? The common answer
# is **tiling**: cut the image into tiles of the encoder's size, encode each one, and add a small
# thumbnail of the whole image. The grid of tiles should match the image's shape. These go into
# `patch.py`.

# %% tags=["export=omni/vision/patch.py"]
def visual_tokens(image_size, patch, merge=1):
    """Tokens for one square image: (image_size / patch)^2 patches, merged merge x merge."""
    return (image_size // patch) ** 2 // (merge * merge)


def tile_grid(width, height, tile, max_tiles=6):
    """(columns, rows) of tiles closest to the image's shape, without needless tiles."""
    needed = math.ceil(width / tile) * math.ceil(height / tile)
    grids = [(c, r) for c in range(1, max_tiles + 1) for r in range(1, max_tiles // c + 1)]
    return min(grids, key=lambda g: (abs(math.log(g[0] / g[1] * height / width)),
                                     abs(g[0] * g[1] - min(needed, max_tiles))))

# %% [markdown]
# Compare token budgets, and check that pixel shuffle keeps every number.

# %%
from omni.vision.compress import pixel_shuffle
from omni.vision.patch import tile_grid, visual_tokens

for size, patch, merge in [(64, 8, 1), (64, 8, 2), (224, 16, 1), (224, 16, 2), (448, 16, 2)]:
    tokens = visual_tokens(size, patch, merge)
    print(f"{size}px, patch {patch}, merge {merge}x{merge}: {tokens} tokens")
merged = pixel_shuffle(features[:, 1:], 2)
print(features[:, 1:].shape, "->", merged.shape, "same numbers:",
      torch.equal(merged.sort(-1).values.flatten().sort().values,
                  features[:, 1:].flatten().sort().values))
print("a 1600 x 900 photo in 448-pixel tiles:", tile_grid(1600, 900, 448), "(columns, rows)")

# %% [markdown]
# **Expected output**
#
# ```text
# 64px, patch 8, merge 1x1: 64 tokens
# 64px, patch 8, merge 2x2: 16 tokens
# 224px, patch 16, merge 1x1: 196 tokens
# 224px, patch 16, merge 2x2: 49 tokens
# 448px, patch 16, merge 2x2: 196 tokens
# torch.Size([2, 64, 64]) -> torch.Size([2, 16, 256]) same numbers: True
# a 1600 x 900 photo in 448-pixel tiles: (2, 1) (columns, rows)
# ```

# %% [markdown]
# ## 5. Training examples: placeholders and masks
#
# How does an image get into a sentence? The prompt holds a placeholder token, `<|image|>`. Before
# training, we replace it with as many slots as the image has visual tokens. Later the model puts
# the image's vectors into those slots.
#
# We train only on the answer. The labels for the image slots and the question are set to −100,
# which PyTorch's loss skips. Otherwise the model would waste effort predicting the question.
#
# **By hand:** prompt `<|image|>how many?` with 3 visual tokens and answer `two` becomes
# `[img, img, img, how, many, ?, two, eos]`. Only `two` and `eos` are learned. This becomes
# `omni/data/multimodal/collate.py`.

# %% tags=["export=omni/data/multimodal/collate.py"]
import random

import numpy as np
import torch
import torch.nn.functional as F

from omni.core.device import DEVICE
from omni.data.multimodal.image_text import load_records, make_scene

IGNORE = -100  # a label with this value adds nothing to the loss


def expand_placeholders(ids, token_id, count):
    """Replace each token_id in ids by count copies: one slot per media token."""
    out = []
    for i in ids:
        out.extend([i] * count if i == token_id else [i])
    return out


def build_example(tok, prompt, answer, counts):
    """(input ids, labels) for one prompt and answer; only the answer and <|eos|> are learned."""
    ids = tok.encode(prompt)
    for name, count in counts.items():
        ids = expand_placeholders(ids, tok.special[name], count)
    target = tok.encode(answer) + [tok.special["<|eos|>"]]
    full, labels = ids + target, [IGNORE] * len(ids) + target
    return full[:-1], labels[1:]  # each position predicts the next token


def collate(examples, pad_id):
    """Pad (ids, labels) pairs to one length: (ids, labels, mask of real tokens), each (B, T)."""
    width = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), width), pad_id)
    labels = torch.full((len(examples), width), IGNORE)
    for row, (x, y) in enumerate(examples):
        ids[row, :len(x)], labels[row, :len(y)] = torch.tensor(x), torch.tensor(y)
    return ids, labels, ids != pad_id

# %% [markdown]
# Chapter 05's training loop asks its data for `get_batch(split, batch_size, seq_len, device)` and
# passes the result to the model. So the image data offers the same method. It returns the token
# ids and the images together, and the labels. Synthetic data draws a fresh scene every time.

# %% tags=["export=omni/data/multimodal/collate.py"]
def to_images(batch_pixels, size):
    """(B, H, W, 3) uint8 arrays -> (B, 3, size, size) floats in [-1, 1]."""
    x = torch.as_tensor(np.stack(batch_pixels)).permute(0, 3, 1, 2).float() / 127.5 - 1
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
    return x


class ImageTextBatches:
    """Image-text batches for Chapter 05's loop: ({"input_ids", "image"}, labels)."""

    def __init__(self, source, tok, n_visual, image_size, task="both", seed=0):
        self.tok, self.n_visual, self.size, self.task = tok, n_visual, image_size, task
        self.rng = random.Random(seed)
        records = None if source == "synthetic:shapes" else load_records(source)
        held_out = max(1, len(records) // 20) if records else 0
        self.train = records[held_out:] if records else None
        self.val = records[:held_out] if records else [make_scene(10**6 + i) for i in range(256)]
        self.meta = {"vocab_size": tok.vocab_size}

    def pairs(self, record):
        """The (prompt, answer) pairs of this task for one record."""
        out = [("<|image|>caption:", " " + record["caption"])] if self.task != "qa" else []
        if self.task != "caption":
            out += [(f"<|image|>{qa['q']}", " " + qa["a"]) for qa in record.get("qa", [])]
        return out

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """One random (prompt, answer) pair for each of batch_size images."""
        if split == "train" and self.train is None:
            chosen = [make_scene(self.rng.randrange(10**6)) for _ in range(batch_size)]
        else:
            chosen = [self.rng.choice(self.train if split == "train" else self.val)
                      for _ in range(batch_size)]
        pairs = [self.rng.choice(self.pairs(r)) for r in chosen]
        examples = [build_example(self.tok, p, a, {"<|image|>": self.n_visual}) for p, a in pairs]
        ids, labels, _ = collate(examples, self.tok.special["<|pad|>"])
        images = to_images([r["image"] for r in chosen], self.size)
        return {"input_ids": ids.to(device), "image": images.to(device)}, labels.to(device)

# %% [markdown]
# Train a small tokenizer on the scenes' words, then build the hand example and a real batch.

# %%
from omni.data.multimodal.collate import IGNORE, ImageTextBatches, build_example
from omni.tokenizers.bpe import BPETokenizer

scenes = [make_scene(10**7 + i) for i in range(2000)]
corpus = "\n".join(s["caption"] + "\n" + "\n".join(q["q"] + " " + q["a"] for q in s["qa"])
                   for s in scenes)
tok = BPETokenizer.train(corpus, vocab_size=512)
ids, labels = build_example(tok, "<|image|>how many shapes are there?", " two", {"<|image|>": 3})
print([tok.decode([i]) for i in ids])
print([tok.decode([t]) if t != IGNORE else "·" for t in labels])
batch, y = ImageTextBatches("synthetic:shapes", tok, 16, 64).get_batch("train", 4)
print(batch["input_ids"].shape, batch["image"].shape, y.shape)

# %% [markdown]
# **Expected output** (token splits depend on the tokenizer)
#
# ```text
# ['<|image|>', '<|image|>', '<|image|>', 'how', ' many', ' shapes', ' are', ' there', '?', ' two']
# ['·', '·', '·', '·', '·', '·', '·', '·', ' two', '<|eos|>']
# torch.Size([4, 31]) torch.Size([4, 3, 64, 64]) torch.Size([4, 31])
# ```

# %% [markdown]
# ## 6. Put it together
#
# Two pieces finish the model. An **image connector** runs encoder, compression and projector, so
# one image becomes a fixed number of vectors. A **multimodal language model** looks up the token
# vectors as usual, then writes the connector's vectors into the placeholder slots. Chapter 06's
# model accepts ready-made vectors through `embeds`, so the language model itself does not change.
#
# The multimodal model is written for any kind of media. Chapter 14 adds a sound connector, and
# Chapter 15 uses both. This becomes `omni/vision/vlm.py`.

# %% tags=["export=omni/vision/vlm.py"]
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.multimodal.collate import ImageTextBatches, build_example, to_images
from omni.data.multimodal.image_text import load_records, make_scene
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.tokenizers.bpe import BPETokenizer
from omni.train.loop import train
from omni.vision.compress import pixel_shuffle
from omni.vision.projector import make_projector
from omni.vision.vit import ViT


class ImageConnector(nn.Module):
    """Encoder, then token compression, then projector: one image becomes n_tokens vectors."""

    def __init__(self, encoder, d_model, projector="mlp2", compress="none"):
        super().__init__()
        self.encoder, self.merge = encoder, 2 if compress == "pixel_shuffle_2x2" else 1
        self.n_tokens = encoder.grid ** 2 // self.merge ** 2
        self.projector = make_projector(projector, encoder.width * self.merge ** 2, d_model)

    def n_tokens_for(self, images):
        """Tokens these images become: the same for every image."""
        return self.n_tokens

    def forward(self, images):
        """(B, 3, H, W) images -> (B, n_tokens, d_model)."""
        features = self.encoder.patch_features(images)
        if self.merge > 1:
            features = pixel_shuffle(features, self.merge)
        return self.projector(features)

# %% [markdown]
# The multimodal model. `masked_scatter` fills the placeholder slots in order, so example 0's
# slots get example 0's vectors, and so on.

# %% tags=["export=omni/vision/vlm.py"]
class MultimodalLM(nn.Module):
    """A language model that reads media: connector outputs replace placeholder tokens."""

    def __init__(self, lm, connectors, token_ids):
        super().__init__()
        self.lm, self.connectors = lm, nn.ModuleDict(connectors)
        self.token_ids = dict(token_ids)  # connector name -> placeholder token id

    def embed(self, input_ids, media):
        """Token vectors, with each connector's vectors written into its placeholder slots."""
        x = self.lm.tok_emb(input_ids)
        for name, inputs in media.items():
            if inputs is None:
                continue
            vectors = self.connectors[name](inputs)
            slots = input_ids == self.token_ids[name]
            assert slots.sum() == vectors.shape[0] * vectors.shape[1], f"{name}: slots != tokens"
            x = x.masked_scatter(slots[..., None].expand_as(x), vectors.to(x.dtype))
        return x

    def forward(self, batch, targets=None, cache=None, rope=None):
        """batch: {"input_ids": (B, T), plus media by connector name} -> (logits, loss)."""
        ids = batch["input_ids"]
        media = {name: batch.get(name) for name in self.connectors}
        return self.lm(ids, targets, cache=cache, embeds=self.embed(ids, media), rope=rope)

# %% [markdown]
# Writing an answer works like Chapter 06's cached decoding. The first pass reads the image and the
# question and fills the cache. Then each new token is one short step. We pick the most likely
# token each time, which suits short factual answers.

# %% tags=["export=omni/vision/vlm.py"]
@torch.no_grad()
def answer(model, tok, media, prompt, max_new_tokens=16):
    """Greedy answer to prompt (with placeholders) about media, e.g. {"image": (1, 3, H, W)}."""
    model.eval()
    counts = {f"<|{name}|>": c.n_tokens_for(media[name])
              for name, c in model.connectors.items() if name in media}
    device = next(model.parameters()).device
    media = {name: x.to(device) for name, x in media.items()}  # the inputs go where the model is
    ids = torch.tensor([build_example(tok, prompt, "", counts)[0]], device=device)  # the prompt
    cache = model.lm.new_cache()
    logits, _ = model({"input_ids": ids, **media}, cache=cache)
    out, eos = [], tok.special["<|eos|>"]
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        if token == eos:
            break
        out.append(token)
        logits, _ = model.lm(torch.tensor([[token]], device=device), cache=cache)
    return tok.decode(out).strip()

# %% [markdown]
# Last, the builder. The config decides every part: which encoder (`vision.encoder`), how to
# compress and project, the language model's shape (`model.*`), whether to start from saved weights
# (`train.init_from`), and what stays frozen. A saved checkpoint is a local folder or
# `artifact:<id>`, which `omni fetch` downloads.

# %% tags=["export=omni/vision/vlm.py"]
def resolve_checkpoint(spec):
    """A checkpoint folder from 'artifact:<id>' (downloaded and verified) or a local path."""
    if spec.startswith("artifact:"):
        from omni.core.artifacts import fetch
        return fetch(spec.removeprefix("artifact:"))
    return Path(spec)


def load_weights(module, folder, prefix="", partial=False):
    """Load the tensors under prefix from folder/model.safetensors; partial allows missing parts."""
    state = load_file(str(Path(folder) / "model.safetensors"))
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    missing, unexpected = module.load_state_dict(sub, strict=False)
    params = dict(module.named_parameters(remove_duplicate=False))
    loaded = {id(params[k]) for k in sub if k in params}
    lost = [k for k in missing if id(params.get(k)) not in loaded]  # tied weights load once
    if unexpected or (lost and not partial):
        raise ValueError(f"{folder}: unexpected {unexpected[:3]}, missing {lost[:3]}")


def build_encoder(v, pretrained=True):
    """The image encoder that vision.encoder names; pretrained=False skips loading its weights."""
    if v.encoder == "reused:vision_encoder":
        from omni.vision.reused_siglip import SiglipVisionTower, load_siglip2
        return load_siglip2() if pretrained else SiglipVisionTower()
    vit = ViT(v.image_size, v.patch_size, v.width, v.layers, v.heads)
    if pretrained and v.encoder and v.encoder.startswith("scratch:"):  # e.g. scratch:ch13/vit-tiny
        spec = v.encoder.removeprefix("scratch:")
        folder = resolve_checkpoint(spec if "/" not in spec or Path(spec).exists()
                                    else f"artifact:{spec}")
        load_weights(vit, folder, "connectors.image.encoder.")
    return vit

# %% [markdown]
# The builder also freezes parts. During the **alignment stage**, the encoder and the language model stay
# fixed and only the projector learns, so it cannot damage what they already know.

# %% tags=["export=omni/vision/vlm.py"]
def freeze(model, names):
    """Stop training the named parts: 'vision.encoder', 'audio.encoder' or 'lm'."""
    parts = {"vision.encoder": [("image", "encoder"), ("video", "frames.encoder")],
             "audio.encoder": [("audio", "encoder")]}
    targets = [model.lm] if "lm" in names else []
    for name in names:
        targets += [model.connectors[c].get_submodule(path) for c, path in parts.get(name, [])
                    if c in model.connectors]
    for target in targets:
        for p in target.parameters():
            p.requires_grad_(False)


def initialize(model, cfg, frozen=(), pretrained=True):
    """Load train.init_from (a language model, or a whole earlier stage), then freeze parts."""
    if pretrained and cfg.train.init_from:
        folder = resolve_checkpoint(cfg.train.init_from)
        keys = load_file(str(folder / "model.safetensors")).keys()
        whole = any(k.startswith("lm.") for k in keys)  # an earlier stage: new parts start fresh
        load_weights(model if whole else model.lm, folder, partial=whole)
    freeze(model, list(cfg.train.freeze) + list(frozen))
    return model


def build_vlm(cfg, tok, pretrained=True):
    """A MultimodalLM with an image connector; pretrained=False only builds it, for loading."""
    cfg.model.vocab_size = tok.vocab_size
    lm = ModernGPT(ModernConfig.from_config(cfg))
    connector = ImageConnector(build_encoder(cfg.vision, pretrained), cfg.model.d_model,
                               cfg.vision.projector, cfg.vision.token_compress)
    model = MultimodalLM(lm, {"image": connector}, {"image": tok.special["<|image|>"]})
    frozen = ["vision.encoder"] if cfg.vision.freeze_encoder else []
    return initialize(model, cfg, frozen, pretrained)

# %% [markdown]
# The stages in this chapter share one body. It finds the tokenizer: the configured one, the one
# saved with `train.init_from`, the one from an earlier attempt of this run, or a new one trained on
# the data's text. Then it builds the model and the data, and calls Chapter 05's `train`. So
# checkpoints, `--resume auto` and Chapter 08's speed-ups all work here too.

# %% tags=["export=omni/vision/vlm.py"]
def media_text(cfg, count=2000):
    """Captions and question-answer text from the configured data, for training a tokenizer."""
    path = cfg.data.path or "synthetic:shapes"
    records = ([make_scene(10**7 + i) for i in range(count)] if path == "synthetic:shapes"
               else load_records(cfg.resolve(path)))
    return "\n".join(r["caption"] + "\n" + "\n".join(q["q"] + " " + q["a"] for q in r["qa"])
                     for r in records)


def stage_tokenizer(cfg, run_dir, corpus=media_text):
    """The tokenizer for a media stage; saved as run_dir/tokenizer.json."""
    saved = Path(run_dir) / "tokenizer.json"
    if cfg.data.tokenizer:
        tok = BPETokenizer.load(cfg.resolve(cfg.data.tokenizer))
    elif cfg.train.init_from:
        tok = BPETokenizer.load(resolve_checkpoint(cfg.train.init_from) / "tokenizer.json")
    elif saved.exists():
        tok = BPETokenizer.load(saved)  # a restarted run keeps its tokenizer
    else:
        tok = BPETokenizer.train(corpus(cfg), vocab_size=cfg.model.vocab_size)
    tok.save(saved)
    return tok


def train_vlm(cfg, task, resume=None, hooks=None, device=DEVICE):
    """Train a vision-language model on 'caption', 'qa' or 'both'; return (model, tok, summary)."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = stage_tokenizer(cfg, run_dir)
    model = build_vlm(cfg, tok)
    source = cfg.data.path or "synthetic:shapes"
    source = source if source == "synthetic:shapes" else cfg.resolve(source)
    data = ImageTextBatches(source, tok, model.connectors["image"].n_tokens, cfg.vision.image_size,
                            task, cfg.run.seed)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, summary

# %% [markdown]
# Finally, the score we care about: ask every question, and count exact answers.

# %% tags=["export=omni/vision/vlm.py"]
def vqa_accuracy(model, tok, records, image_size):
    """Share of questions answered exactly right (visual question answering accuracy)."""
    device = next(model.parameters()).device
    right = total = 0
    for record in records:
        image = to_images([record["image"]], image_size).to(device)
        for qa in record["qa"]:
            right += answer(model, tok, {"image": image}, f"<|image|>{qa['q']}") == qa["a"]
            total += 1
    return right / total

# %% [markdown]
# ## 7. Train a tiny vision-language model
#
# Now train everything at once: the Vision Transformer from scratch, the projector and a small
# language model. Half the examples ask for a **caption**, half ask a question. Captioning is how
# many vision encoders learn in the first place; questions teach the model to look for one detail.
#
# We measure **visual question answering (VQA) accuracy**: the share of questions about the 50
# held-out images answered exactly right. The model never trains on those images.

# %%
from omni.core.config import load_config
from omni.vision.vlm import answer, build_vlm, train_vlm, vqa_accuracy

cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs"])
if SMOKE:  # a quick run saves apart from the real one
    cfg.train.max_steps, cfg.eval.every_steps, cfg.run.name = 60, 60, "ch13-quick"
held_out = load_records(SAMPLES / "annotations.jsonl")
torch.manual_seed(0)
print(f"before training: {vqa_accuracy(build_vlm(cfg, tok), tok, held_out, 64):.0%}")
start = time.perf_counter()
model, tok, result = train_vlm(cfg, "both")
print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f} "
      f"in {time.perf_counter() - start:.0f} s")
questions_total = sum(len(r["qa"]) for r in held_out)
score = vqa_accuracy(model, tok, held_out, 64)
print(f"after training: {score:.0%} of {questions_total} questions")

# %% [markdown]
# **Expected output** (about a minute; times vary by machine)
#
# ```text
# before training: 0%
# step    250 | loss 0.463 | lr 0.002876
# ...
# step   1500 | loss 0.1958 | lr 0.0003 | val_loss 0.1715
# loss 5.97 -> 0.20 in 47 s
# after training: 77% of 213 questions
# ```

# %% [markdown]
# Which questions are hard? Split the score by kind of question, and look at one caption.

# %%
from omni.data.multimodal.collate import to_images

kinds = {"how many": "counting", "what color": "color", "what shape": "place",
         "is there": "existence"}
for prefix, kind in kinds.items():
    subset = [{**r, "qa": [q for q in r["qa"] if q["q"].startswith(prefix)]} for r in held_out]
    subset = [r for r in subset if r["qa"]]
    print(f"{kind:10s} {vqa_accuracy(model, tok, subset, 64):4.0%}")
image = to_images([held_out[0]["image"]], 64)
print("caption:", answer(model, tok, {"image": image}, "<|image|>caption:"))
print("truth:  ", held_out[0]["caption"])

# %% [markdown]
# **Expected output**
#
# ```text
# counting   100%
# color       62%
# place       68%
# existence   84%
# caption: a blue square at the bottom right and a yellow square at the top left
# truth:   a yellow square at the bottom right and a blue square at the top left
# ```
#
# Counting is easiest: the number of colored areas is a simple signal. Look at the caption: both
# shapes and both places are right, but the colors are swapped. Tying the right color to the right
# object, called **binding**, is the hard part for small models, and the color questions show it.
# More steps or a wider encoder help; try it in the exercises.

# %% [markdown]
# ## 8. Reusing a strong encoder
#
# Training an encoder on real photos takes millions of images. So most open models reuse a
# pretrained one and train only the projector and the language model. This curriculum allows
# exactly three such parts, and teaches a from-scratch replacement for each.
#
# > **♻️ Reused component:** SigLIP2-base vision encoder by Google (license Apache-2.0, Hugging Face
# > revision 75de2d55ec2d). It is a Vision Transformer with 86 million parameters, trained on
# > billions of image-text pairs. From-scratch alternative: the Vision Transformer from section 3,
# > saved as `ch13/vit-tiny` (`vision.encoder = "scratch:ch13/vit-tiny"`).
#
# We do not import a big library for it. SigLIP2's encoder is the same kind of transformer you just
# built, with a convolution as the patch layer. So we write it in plain PyTorch, with the layer names
# of the published weights, and load those weights directly. This becomes
# `omni/vision/reused_siglip.py`.

# %% tags=["export=omni/vision/reused_siglip.py"]
import torch.nn as nn
import torch.nn.functional as F

REPO = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"  # a fixed version: reproducible results


class SiglipAttention(nn.Module):
    """Bidirectional multi-head attention with separate query, key, value and output layers."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj = nn.Linear(width, width), nn.Linear(width, width)
        self.v_proj, self.out_proj = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x):
        """(B, T, C) -> (B, T, C); every token sees every token."""
        B, T, C = x.shape
        q, k, v = (p(x).view(B, T, self.heads, -1).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(y.transpose(1, 2).reshape(B, T, C))

# %% [markdown]
# A layer: attention, then a feed-forward block with the tanh form of the Gaussian error linear
# unit (GELU), each with layer normalization first.

# %% tags=["export=omni/vision/reused_siglip.py"]
class SiglipLayer(nn.Module):
    """Pre-norm transformer layer: attention, then a GELU feed-forward block."""

    def __init__(self, width, heads, hidden):
        super().__init__()
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(width, 1e-6), nn.LayerNorm(width, 1e-6)
        self.self_attn = SiglipAttention(width, heads)
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(width, hidden), "fc2": nn.Linear(hidden, width)})

    def forward(self, x):
        """Attention, then the feed-forward block, each added back to x."""
        x = x + self.self_attn(self.layer_norm1(x))
        h = F.gelu(self.mlp["fc1"](self.layer_norm2(x)), approximate="tanh")
        return x + self.mlp["fc2"](h)

# %% [markdown]
# The tower: a convolution cuts and embeds the 16 × 16 patches in one step, learned positions are
# added, and 12 layers follow. Unlike our ViT, it has no classification token, so every output
# vector belongs to a patch. Images use the same −1 to 1 scale as ours; they are resized to 224 ×
# 224 pixels first.

# %% tags=["export=omni/vision/reused_siglip.py"]
class SiglipVisionTower(nn.Module):
    """SigLIP's image encoder in plain PyTorch, with the published weights' layer names."""

    def __init__(self, image_size=224, patch_size=16, width=768, layers=12, heads=12,
                 hidden=3072):
        super().__init__()
        self.image_size, self.width, self.grid = image_size, width, image_size // patch_size
        self.embeddings = nn.ModuleDict({
            "patch_embedding": nn.Conv2d(3, width, patch_size, stride=patch_size),
            "position_embedding": nn.Embedding(self.grid ** 2, width)})
        self.encoder = nn.ModuleDict({"layers": nn.ModuleList(
            SiglipLayer(width, heads, hidden) for _ in range(layers))})
        self.post_layernorm = nn.LayerNorm(width, eps=1e-6)

    def patch_features(self, images):
        """(B, 3, H, W) in [-1, 1] -> (B, grid * grid, width), resizing to image_size first."""
        if images.shape[-1] != self.image_size:
            images = F.interpolate(images, size=(self.image_size,) * 2, mode="bilinear",
                                   antialias=True)
        x = self.embeddings["patch_embedding"](images).flatten(2).transpose(1, 2)
        x = x + self.embeddings["position_embedding"].weight
        for layer in self.encoder["layers"]:
            x = layer(x)
        return self.post_layernorm(x)


def load_siglip2(revision=REVISION):
    """Download SigLIP2-base (about 1.5 GB, once) and return its vision tower with those weights."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(REPO, "model.safetensors", revision=revision)
    tower = SiglipVisionTower()
    with safe_open(path, "pt") as f:  # read only the vision tower's tensors
        state = {k.removeprefix("vision_model."): f.get_tensor(k) for k in f.keys()
                 if k.startswith("vision_model.") and not k.startswith("vision_model.head.")}
    tower.load_state_dict(state)
    return tower.eval()

# %% [markdown]
# The real weights are a 1.5 GB download, so the chapter runs a tiny tower with random weights to
# show the shapes. Set `vision.encoder = "reused:vision_encoder"` to use the real one. The chapter's
# tests check that this code gives the same numbers as the reference implementation in the
# `transformers` library.

# %%
from omni.vision.reused_siglip import SiglipVisionTower
from omni.vision.vlm import ImageConnector

tower = SiglipVisionTower(image_size=64, patch_size=16, width=32, layers=1, heads=2, hidden=64)
print(tower.patch_features(to_images([held_out[0]["image"]], 64)).shape)
full = SiglipVisionTower()
print(f"full size: {sum(p.numel() for p in full.parameters()) / 1e6:.1f}M parameters, "
      f"{ImageConnector(full, 512, compress='pixel_shuffle_2x2').n_tokens} tokens per image")

# %% [markdown]
# **Expected output**
#
# ```text
# torch.Size([1, 16, 32])
# full size: 85.8M parameters, 49 tokens per image
# ```

# %% [markdown]
# ## 9. The two training stages
#
# With a reused encoder and a pretrained language model, training runs in two stages:
#
# 1. Alignment (`omni train align`): encoder and language model frozen; only the projector
#    learns, from captions. It learns to translate image features into the model's "words".
# 2. **Instruction tuning** (`omni train vlm-sft`): the projector and the language model learn to
#    answer questions. The encoder usually stays frozen.
#
# Both call `train_vlm` with a different task. These become `omni/train/stages/align.py` and
# `omni/train/stages/vlm_sft.py`.

# %% tags=["export=omni/train/stages/align.py"]
from omni.core.device import DEVICE
from omni.vision.vlm import train_vlm


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Alignment: encoder and language model frozen; the projector learns from captions."""
    cfg.train.freeze = sorted(set(cfg.train.freeze) | {"lm", "vision.encoder"})
    return train_vlm(cfg, "caption", resume, hooks, device)[2]

# %% [markdown]
# The second stage keeps whatever `train.freeze` and `vision.freeze_encoder` say.

# %% tags=["export=omni/train/stages/vlm_sft.py"]
from omni.core.device import DEVICE
from omni.vision.vlm import train_vlm


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Instruction tuning: the projector and the language model learn to answer questions."""
    return train_vlm(cfg, "qa", resume, hooks, device)[2]

# %% [markdown]
# Count what each stage trains, with the full-size reused encoder and a 60-million-parameter
# language model (Chapter 06's full size). Alignment trains under 2% of the weights, so it is fast
# and safe.

# %%
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.vision.vlm import MultimodalLM, freeze


def trainable(stage_freeze):
    """(trainable, total) parameters of a full-size model with the given parts frozen."""
    lm = ModernGPT(ModernConfig(vocab_size=32768, d_model=640, n_layers=10, n_heads=10,
                                n_kv_heads=5))
    mm = MultimodalLM(lm, {"image": ImageConnector(full, 640, compress="pixel_shuffle_2x2")},
                      {"image": 0})
    freeze(mm, stage_freeze)
    params = list(mm.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)


for stage, frozen in [("align", ["lm", "vision.encoder"]), ("vlm-sft", ["vision.encoder"])]:
    n, total = trainable(frozen)
    print(f"{stage:8s} trains {n / 1e6:5.1f}M of {total / 1e6:.0f}M parameters ({n / total:.1%})")

# %% [markdown]
# **Expected output**
#
# ```text
# align    trains   2.4M of 155M parameters (1.5%)
# vlm-sft  trains  68.8M of 155M parameters (44.5%)
# ```
#
# Full runs use these stages on real photos; `configs/align.toml` and `configs/full.toml` hold the
# settings, and the reference results are saved in `expected/` once they are measured.

# %% [markdown]
# ## 10. The whole chapter in one command
#
# The function below trains a vision-language model from a config, then reports its accuracy on
# the 50 held-out images. It goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Train a vision-language model from a config and report held-out question accuracy."""
    import argparse
    from pathlib import Path

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.data.multimodal.image_text import load_records
    from omni.vision.vlm import train_vlm, vqa_accuracy

    parser = argparse.ArgumentParser(description="Chapter 13: images as tokens")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, tok, result = train_vlm(cfg, "both", resume=resolve_resume(args.resume, cfg),
                                   device=args.device)
    samples = Path(cfg.resolve("data/samples/images/annotations.jsonl"))
    accuracy = vqa_accuracy(model, tok, load_records(samples), cfg.vision.image_size)
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f}, "
          f"held-out question accuracy {accuracy:.0%}")

# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch13-summary",
      f"train.max_steps={40 if SMOKE else 300}", "eval.every_steps=1000"])

# %% [markdown]
# **Expected output** (300 steps; the full smoke config uses 1,500)
#
# ```text
# loss 5.97 -> 0.34, held-out question accuracy 75%
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | "slots != tokens" error | The placeholder was not expanded, or the image size does not match the encoder | Expand with `build_example`; resize images to `vision.image_size` |
# | The model ignores the image and guesses common answers | The projector is untrained, or images are not normalized | Run alignment first; scale pixels to −1 to 1 |
# | Answers get worse after instruction tuning | The language model forgets, or the learning rate is too high | Freeze the encoder; lower the learning rate; mix in some text-only data |
# | Training is slow and memory runs out | Too many visual tokens per image | Pixel shuffle; smaller images; fewer tiles |
# | The loss includes the question tokens | Labels were not masked | Set prompt labels to −100, as `build_example` does |

# %% [markdown]
# ## Scale-up path
#
# - **Real photos:** set `vision.encoder = "reused:vision_encoder"` and start from Chapter 06's
#   model (`train.init_from = "artifact:ch06/modern-base"`). Run `align`, then `vlm-sft`, on
#   Visual Genome (`configs/align.toml`, `configs/full.toml`).
# - **Your own encoder:** train the Vision Transformer on captions at a larger size, then use it with
#   `vision.encoder = "scratch:ch13/vit-tiny"`.
# - **Big and wide images:** tile them with `tile_grid` and add a thumbnail (bonus 01).

# %% [markdown]
# ## Recap
#
# - An image becomes patches, and a Vision Transformer turns each patch into a vector.
# - Pixel shuffle merges neighbors, so an image costs four times fewer tokens.
# - A projector maps image vectors into the language model's space, into placeholder slots.
# - Train on answers only: mask the image slots and the question with −100.
# - Align with everything frozen but the projector, then tune the model to answer questions.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** count the visual tokens for several resolutions and settings.
# 2. **Core:** replace the projector with a small resampler that always outputs 8 tokens.
# 3. **Stretch:** cut a wide image into tiles plus a thumbnail.
#
# ## Further reading
#
# - [Modality components](../../docs/resources.md#7-modality-components): vision encoders such as
#   SigLIP, and open vision-language models.
# - [Multimodal datasets](../../docs/resources.md#10-multimodal-datasets): FineVision, Visual Genome
#   and more.
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): how
#   full omni models connect their encoders.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
