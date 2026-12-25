# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

import json
import random
import struct
import zlib
from pathlib import Path

import numpy as np


def write_png(path, pixels):
    """Save a (H, W, 3) uint8 array as an 8-bit RGB PNG file."""
    h, w, _ = pixels.shape
    raw = b"".join(b"\0" + pixels[y].tobytes() for y in range(h))  # filter 0 (none) per row

    def chunk(kind, data):
        """One PNG chunk: length, type, data, checksum."""
        checksum = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + checksum

    head = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8 bits, color type 2 (RGB)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
                           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def read_png(path):
    """Load an image as a (H, W, 3) uint8 array (Pillow if installed, else plain RGB PNG)."""
    try:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))
    except ImportError:
        pass
    data = Path(path).read_bytes()
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(data):
        (size,), kind = struct.unpack(">I", data[pos:pos + 4]), data[pos + 4:pos + 8]
        body, pos = data[pos + 8:pos + 8 + size], pos + 12 + size
        if kind == b"IHDR":
            w, h, depth, color = struct.unpack(">IIBB", body[:10])
            assert (depth, color) == (8, 2), "only 8-bit RGB without Pillow"
        idat += body if kind == b"IDAT" else b""
    rows, stride = zlib.decompress(idat), w * 3
    out = np.zeros((h, stride), dtype=np.int32)
    for y in range(h):
        start = y * (stride + 1)  # each row: one filter byte, then the pixel bytes
        line = np.frombuffer(rows, np.uint8, stride, start + 1).astype(np.int32)
        out[y] = unfilter(rows[start], line, out[y - 1] if y else np.zeros(stride, np.int32))
    return out.astype(np.uint8).reshape(h, w, 3)


def unfilter(kind, line, up, bpp=3):
    """Undo one PNG row filter: 0 none, 1 left, 2 up, 3 average, 4 Paeth."""
    if kind in (0, 2):
        return line if kind == 0 else (line + up) % 256
    out = line.copy()
    for i in range(len(line)):
        left, corner = (out[i - bpp], up[i - bpp]) if i >= bpp else (0, 0)
        if kind == 1:
            guess = left
        elif kind == 3:
            guess = (left + up[i]) // 2
        else:  # Paeth: whichever neighbor is closest to left + up - corner
            p = left + up[i] - corner
            guess = min((abs(p - left), 0, left), (abs(p - up[i]), 1, up[i]),
                        (abs(p - corner), 2, corner))[2]
        out[i] = (line[i] + guess) % 256
    return out


COLORS = {"red": (220, 40, 40), "green": (40, 170, 60), "blue": (40, 80, 220),
          "yellow": (235, 200, 30)}
SHAPES = ("circle", "square", "triangle")
CELLS = ("top left", "top right", "bottom left", "bottom right")
NUMBERS = ("zero", "one", "two", "three")


def draw(pixels, shape, color, cell):
    """Paint one shape into one cell of the 2 x 2 grid."""
    half = pixels.shape[0] // 2
    yy, xx = np.mgrid[0:half, 0:half]
    c, r = (half - 1) / 2, half * 0.35
    if shape == "circle":
        mask = (yy - c) ** 2 + (xx - c) ** 2 <= r * r
    elif shape == "square":
        mask = (abs(yy - c) <= 0.85 * r) & (abs(xx - c) <= 0.85 * r)
    else:  # a triangle pointing up
        mask = (yy >= c - r) & (yy <= c + r) & (abs(xx - c) <= (yy - c + r) / 2)
    y0, x0 = (cell // 2) * half, (cell % 2) * half
    pixels[y0:y0 + half, x0:x0 + half][mask] = COLORS[color]


def make_scene(seed, size=64):
    """A scene of 1 to 3 shapes: {"image": (size, size, 3) uint8, "caption": str, "qa": [...]}."""
    rng = random.Random(seed)
    pixels = np.full((size, size, 3), 245, dtype=np.uint8)
    items = [(rng.choice(SHAPES), rng.choice(list(COLORS)), cell)
             for cell in rng.sample(range(4), rng.randint(1, 3))]
    for shape, color, cell in items:
        draw(pixels, shape, color, cell)
    caption = " and ".join(f"a {color} {shape} at the {CELLS[cell]}"
                           for shape, color, cell in items)
    return {"image": pixels, "caption": caption, "qa": questions(items, rng)}


def questions(items, rng):
    """Questions that the image alone decides: counting, colors, places and existence."""
    qa = [{"q": "how many shapes are there?", "a": NUMBERS[len(items)]}]
    kinds = [shape for shape, _, _ in items]
    qa += [{"q": f"what color is the {shape}?", "a": color}
           for shape, color, _ in items if kinds.count(shape) == 1]
    at, cell = {c: shape for shape, _, c in items}, rng.randrange(4)
    qa.append({"q": f"what shape is at the {CELLS[cell]}?", "a": at.get(cell, "nothing")})
    shape, color = rng.choice(SHAPES), rng.choice(list(COLORS))
    present = any(s == shape and c == color for s, c, _ in items)
    qa.append({"q": f"is there a {color} {shape}?", "a": "yes" if present else "no"})
    return qa


def load_records(path):
    """Records from an annotations.jsonl file; image paths are relative to that file."""
    path, records = Path(path), []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        record["image"] = read_png(path.parent / record["image"])
        records.append(record)
    return records
