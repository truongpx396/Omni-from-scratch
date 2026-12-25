# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

import torch.nn as nn


def make_projector(kind, d_in, d_out):
    """Map d_in-wide encoder vectors to d_out: 'mlp2' (Linear, GELU, Linear) or 'linear'."""
    if kind == "linear":
        return nn.Linear(d_in, d_out)
    if kind == "mlp2":
        return nn.Sequential(nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))
    raise ValueError(f"unknown projector {kind!r}: use 'mlp2' or 'linear'")
