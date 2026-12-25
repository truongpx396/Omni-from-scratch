# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 13 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.vision.patch import tile_grid, visual_tokens  # noqa: E402

# %% [markdown]
# ## ch13.e1: token cost
#
# A 1600 × 900 photo gets 2 × 1 tiles plus a thumbnail: 3 × 196 = 588 tokens. That is more than a
# page of text. This is why models cap the number of tiles, and why token compression matters.

# %%
def image_cost(width, height, tile=448, patch=16, merge=2, max_tiles=6):
    """Visual tokens for one image: its tiles, plus a thumbnail when there are several tiles."""
    columns, rows = tile_grid(width, height, tile, max_tiles)
    tiles = columns * rows + (1 if columns * rows > 1 else 0)
    return tiles * visual_tokens(tile, patch, merge)


for size in [(448, 448), (1600, 900), (3000, 1000)]:
    print(size, image_cost(*size), "tokens")

# %% [markdown]
# ## ch13.e2: a resampler
#
# The queries are parameters, so the model learns what to ask the image. Cross-attention lets each
# query gather information from every patch. Flamingo and early Qwen vision models used resamplers. Pixel shuffle is
# simpler and keeps the layout of the image, which is one reason many newer models went back to it.

# %%
class Resampler(nn.Module):
    """n_queries learned queries attend to (B, N, d_in) vectors -> (B, n_queries, d_out)."""

    def __init__(self, d_in, d_out, n_queries=8, heads=2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_out) * 0.02)
        self.inputs = nn.Linear(d_in, d_out)
        self.attn = nn.MultiheadAttention(d_out, heads, batch_first=True)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        """(B, N, d_in) -> (B, n_queries, d_out)."""
        kv = self.inputs(x)
        out, _ = self.attn(self.queries.expand(len(x), -1, -1), kv, kv)
        return self.norm(out)

# %% [markdown]
# ## ch13.e3: dynamic tiling
#
# Resizing to the grid first means every tile has the same size and no pixels are lost at the
# edges. The thumbnail keeps the big picture, so the model knows how the tiles fit together.

# %%
def tile_image(pixels, tile, max_tiles=6):
    """(H, W, 3) uint8 -> list of (tile, tile, 3) uint8 tiles, plus a thumbnail if several."""
    h, w, _ = pixels.shape
    columns, rows = tile_grid(w, h, tile, max_tiles)
    x = torch.as_tensor(pixels).permute(2, 0, 1)[None].float()

    def resize(img, height, width):
        """Resize (1, 3, H, W) floats and return (height, width, 3) uint8."""
        out = F.interpolate(img, size=(height, width), mode="bilinear", antialias=True)
        return out[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()

    big = resize(x, rows * tile, columns * tile)
    tiles = [big[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]
             for r in range(rows) for c in range(columns)]
    return tiles + ([resize(x, tile, tile)] if len(tiles) > 1 else [])


print([t.shape for t in tile_image(np.zeros((900, 1600, 3), np.uint8), 448)])

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(image_cost, Resampler, tile_image)
