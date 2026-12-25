# GENERATED from chapters/ch17_speech_out/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch17_speech_out (see its README for the explanation)."""

import torch


def build_delay(codes, pad):
    """(..., K, T) codes -> (..., K, T + K - 1): codebook k shifted right by k, gaps set to pad."""
    *batch, K, T = codes.shape
    out = torch.full((*batch, K, T + K - 1), pad, dtype=codes.dtype, device=codes.device)
    for k in range(K):
        out[..., k, k:k + T] = codes[..., k, :]
    return out


def unbuild_delay(delayed):
    """The exact inverse of build_delay: (..., K, S) -> (..., K, S - K + 1)."""
    K, T = delayed.shape[-2], delayed.shape[-1] - delayed.shape[-2] + 1
    return torch.stack([delayed[..., k, k:k + T] for k in range(K)], dim=-2)
