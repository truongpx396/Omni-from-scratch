# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 13 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the image tools from the chapter.

# %%
import numpy as np
import torch
import torch.nn as nn

from omni.vision.patch import tile_grid, visual_tokens  # noqa: F401
from omni.vision.vit import ViT
from omni.vision.vlm import ImageConnector

# %% [markdown]
# ## Exercise ch13.e1 (warm-up): how many tokens does an image cost?
#
# A big image is cut into tiles of `tile` pixels (grid from `tile_grid`). Each tile costs
# `visual_tokens(tile, patch, merge)` tokens. When there is more than one tile, a thumbnail of the
# whole image is added, which costs the same as one tile. Return the total.

# %%
def image_cost(width, height, tile=448, patch=16, merge=2, max_tiles=6):
    """Visual tokens for one image: its tiles, plus a thumbnail when there are several tiles."""
    raise NotImplementedError("TODO: tile_grid gives (columns, rows); then count tokens")

# %% [markdown]
# ## Exercise ch13.e2 (core): a resampler
#
# Some models replace the projector with a **resampler**: a fixed number of learned query vectors
# attend to all image vectors and summarize them. The output always has `n_queries` tokens, however
# many patches came in. Build one with `nn.MultiheadAttention(d_out, heads, batch_first=True)`:
# project the inputs to d_out, then let the queries attend to them.

# %%
class Resampler(nn.Module):
    """n_queries learned queries attend to (B, N, d_in) vectors -> (B, n_queries, d_out)."""

    def __init__(self, d_in, d_out, n_queries=8, heads=2):
        super().__init__()
        raise NotImplementedError("TODO: queries, an input projection, and cross-attention")

    def forward(self, x):
        """(B, N, d_in) -> (B, n_queries, d_out)."""
        raise NotImplementedError("TODO: queries attend to the projected inputs")

# %% [markdown]
# ## Exercise ch13.e3 (stretch): dynamic tiling
#
# Resize an image to exactly `columns * tile` by `rows * tile` pixels (grid from `tile_grid`), cut
# it into tiles, and add a thumbnail: the whole image resized to `tile` × `tile`. Return a list of
# (tile, tile, 3) uint8 arrays, tiles first in reading order, the thumbnail last. Skip the
# thumbnail when there is only one tile.

# %%
def tile_image(pixels, tile, max_tiles=6):
    """(H, W, 3) uint8 -> list of (tile, tile, 3) uint8 tiles, plus a thumbnail if several."""
    raise NotImplementedError("TODO: resize with torch.nn.functional.interpolate, then slice")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        results["e1"] = (e1(448, 448) == 196 and e1(1600, 900) == 3 * 196
                         and e1(224, 224, tile=224, patch=16, merge=1) == 196)
    except NotImplementedError:
        results["e1"] = None
    try:
        torch.manual_seed(0)
        resampler = e2(64, 32, n_queries=8)
        same = resampler(torch.randn(2, 16, 64)).shape == resampler(torch.randn(2, 49, 64)).shape
        connector = ImageConnector(ViT(32, 8, 16, 1, 2), 32)
        connector.projector, connector.n_tokens = e2(16, 32, n_queries=8), 8
        out = connector(torch.randn(2, 3, 32, 32))
        out.sum().backward()
        results["e2"] = same and out.shape == (2, 8, 32) and connector.encoder.embed.weight.grad \
            is not None
    except NotImplementedError:
        results["e2"] = None
    try:
        wide = np.zeros((100, 200, 3), dtype=np.uint8)
        wide[:, 100:] = 255  # the right half is white
        tiles = e3(wide, 64)
        results["e3"] = (len(tiles) == 3 and all(t.shape == (64, 64, 3) for t in tiles)
                         and tiles[0].mean() < 10 and tiles[1].mean() > 245
                         and len(e3(np.zeros((64, 64, 3), np.uint8), 64)) == 1)
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(image_cost, Resampler, tile_image)
