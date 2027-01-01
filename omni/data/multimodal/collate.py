# GENERATED from chapters/ch13_vision/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch13_vision (see its README for the explanation)."""

import random

import numpy as np
import torch
import torch.nn.functional as F

from omni.core.device import DEVICE
from omni.data.multimodal.image_text import load_records, make_scene

IGNORE = -100  # a label with this value adds nothing to the loss


def expand_placeholders(ids, token_id, count):
    """Replace each token_id in ids by count copies: one slot per media token."""
    out = []
    for i in ids:
        out.extend([i] * count if i == token_id else [i])
    return out


def build_example(tok, prompt, answer, counts):
    """(input ids, labels) for one prompt and answer; only the answer and <|eos|> are learned."""
    ids = tok.encode(prompt)
    for name, count in counts.items():
        ids = expand_placeholders(ids, tok.special[name], count)
    target = tok.encode(answer) + [tok.special["<|eos|>"]]
    full, labels = ids + target, [IGNORE] * len(ids) + target
    return full[:-1], labels[1:]  # each position predicts the next token


def collate(examples, pad_id):
    """Pad (ids, labels) pairs to one length: (ids, labels, mask of real tokens), each (B, T)."""
    width = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), width), pad_id)
    labels = torch.full((len(examples), width), IGNORE)
    for row, (x, y) in enumerate(examples):
        ids[row, :len(x)], labels[row, :len(y)] = torch.tensor(x), torch.tensor(y)
    return ids, labels, ids != pad_id


def to_images(batch_pixels, size):
    """(B, H, W, 3) uint8 arrays -> (B, 3, size, size) floats in [-1, 1]."""
    x = torch.as_tensor(np.stack(batch_pixels)).permute(0, 3, 1, 2).float() / 127.5 - 1
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
    return x


class ImageTextBatches:
    """Image-text batches for Chapter 05's loop: ({"input_ids", "image"}, labels)."""

    def __init__(self, source, tok, n_visual, image_size, task="both", seed=0):
        self.tok, self.n_visual, self.size, self.task = tok, n_visual, image_size, task
        self.rng = random.Random(seed)
        records = None if source == "synthetic:shapes" else load_records(source)
        held_out = max(1, len(records) // 20) if records else 0
        self.train = records[held_out:] if records else None
        self.val = records[:held_out] if records else [make_scene(10**6 + i) for i in range(256)]
        self.meta = {"vocab_size": tok.vocab_size}

    def pairs(self, record):
        """The (prompt, answer) pairs of this task for one record."""
        out = [("<|image|>caption:", " " + record["caption"])] if self.task != "qa" else []
        if self.task != "caption":
            out += [(f"<|image|>{qa['q']}", " " + qa["a"]) for qa in record.get("qa", [])]
        return out

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """One random (prompt, answer) pair for each of batch_size images."""
        if split == "train" and self.train is None:
            chosen = [make_scene(self.rng.randrange(10**6)) for _ in range(batch_size)]
        else:
            chosen = [self.rng.choice(self.train if split == "train" else self.val)
                      for _ in range(batch_size)]
        pairs = [self.rng.choice(self.pairs(r)) for r in chosen]
        examples = [build_example(self.tok, p, a, {"<|image|>": self.n_visual}) for p, a in pairs]
        ids, labels, _ = collate(examples, self.tok.special["<|pad|>"])
        images = to_images([r["image"] for r in chosen], self.size)
        return {"input_ids": ids.to(device), "image": images.to(device)}, labels.to(device)
