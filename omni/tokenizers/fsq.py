# GENERATED from chapters/ch16_tokenizers_vq_codec/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch16_tokenizers_vq_codec (see its README for the explanation)."""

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
