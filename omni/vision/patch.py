# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

import math


def patchify(images, patch):
    """(B, C, H, W) images -> (B, N, patch * patch * C): patches left to right, top to bottom."""
    B, C, H, W = images.shape
    assert H % patch == 0 and W % patch == 0, "image sides must be multiples of the patch size"
    x = images.reshape(B, C, H // patch, patch, W // patch, patch)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // patch) * (W // patch), patch * patch * C)


def unpatchify(patches, patch, height, width, channels=3):
    """The exact inverse of patchify: (B, N, patch * patch * C) -> (B, C, H, W)."""
    B = patches.shape[0]
    x = patches.reshape(B, height // patch, width // patch, patch, patch, channels)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(B, channels, height, width)


def visual_tokens(image_size, patch, merge=1):
    """Tokens for one square image: (image_size / patch)^2 patches, merged merge x merge."""
    return (image_size // patch) ** 2 // (merge * merge)


def tile_grid(width, height, tile, max_tiles=6):
    """(columns, rows) of tiles closest to the image's shape, without needless tiles."""
    needed = math.ceil(width / tile) * math.ceil(height / tile)
    grids = [(c, r) for c in range(1, max_tiles + 1) for r in range(1, max_tiles // c + 1)]
    return min(grids, key=lambda g: (abs(math.log(g[0] / g[1] * height / width)),
                                     abs(g[0] * g[1] - min(needed, max_tiles))))
