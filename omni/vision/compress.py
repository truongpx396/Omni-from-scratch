# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

import math


def pixel_shuffle(x, factor=2):
    """(B, g * g, C) grid tokens -> (B, (g / f)^2, C * f^2): each f x f block becomes one token."""
    B, N, C = x.shape
    g = math.isqrt(N)
    assert g * g == N and g % factor == 0, "needs a square grid whose side divides by factor"
    x = x.view(B, g // factor, factor, g // factor, factor, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, (g // factor) ** 2, C * factor * factor)
