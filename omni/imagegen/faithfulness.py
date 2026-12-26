# GENERATED from chapters/ch19_imagegen/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch19_imagegen (see its README for the explanation)."""

import numpy as np

from omni.data.multimodal.image_text import CELLS, COLORS

NAMES = list(COLORS)
RGB = np.array([COLORS[n] for n in NAMES], dtype=float)


def cell_colors(pixels, min_share=0.04):
    """For each of the 4 cells: its main shape color, or None if (almost) empty."""
    image = np.asarray(pixels, dtype=float)
    half, out = image.shape[0] // 2, []
    for cell in range(4):
        y0, x0 = (cell // 2) * half, (cell % 2) * half
        block = image[y0:y0 + half, x0:x0 + half].reshape(-1, 3)
        ink = block[np.abs(block - 245).max(axis=1) > 60]  # pixels far from the background
        if len(ink) < min_share * len(block):
            out.append(None)
            continue
        nearest = ((ink[:, None, :] - RGB[None]) ** 2).sum(axis=-1).argmin(axis=1)
        out.append(NAMES[np.bincount(nearest, minlength=len(NAMES)).argmax()])
    return out


def wanted_colors(caption):
    """The color each cell should have according to a caption (None for empty cells)."""
    want = [None] * 4
    for part in caption.split(" and "):
        words = part.split()
        want[CELLS.index(" ".join(words[-2:]))] = words[1]
    return want


def faithfulness(pixels, caption):
    """Share of the 4 cells whose content matches the caption."""
    return sum(g == w for g, w in zip(cell_colors(pixels), wanted_colors(caption),
                                      strict=True)) / 4
