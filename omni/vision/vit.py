# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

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
