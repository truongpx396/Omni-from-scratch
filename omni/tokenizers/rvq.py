# GENERATED from chapters/ch16_tokenizers_vq_codec/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch16_tokenizers_vq_codec (see its README for the explanation)."""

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
