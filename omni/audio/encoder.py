# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

import math

import torch
import torch.nn as nn

from omni.vision.vit import ViTBlock


def sinusoids(length, width, device=None):
    """Fixed position vectors: sines and cosines of the position at many wavelengths."""
    inv = torch.exp(-math.log(10000) / (width // 2 - 1) * torch.arange(width // 2, device=device))
    angles = torch.arange(length, device=device)[:, None] * inv[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class AudioEncoder(nn.Module):
    """Log-mel frames (100 per second) -> vectors at 100 / downsample per second."""

    def __init__(self, n_mels=80, width=256, layers=4, heads=4, downsample=4):
        super().__init__()
        self.n_convs = int(math.log2(downsample))
        self.width, self.frame_rate = width, 100 / downsample
        convs = []
        for i in range(self.n_convs):
            convs += [nn.Conv1d(n_mels if i == 0 else width, width, 3, stride=2, padding=1),
                      nn.GELU()]
        self.convs = nn.Sequential(*convs)
        self.blocks = nn.ModuleList(ViTBlock(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def out_frames(self, n):
        """Frames out for n frames in (works on ints and tensors): each convolution halves."""
        for _ in range(self.n_convs):
            n = (n + 1) // 2
        return n

    def forward(self, mel):
        """(B, n_mels, T) -> (B, out_frames(T), width)."""
        x = self.convs(mel).transpose(1, 2)
        x = x + sinusoids(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
