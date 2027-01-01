# GENERATED from chapters/ch05_pretraining/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch05_pretraining (see its README for the explanation)."""

import json
from pathlib import Path

import numpy as np
import torch

from omni.core.device import DEVICE


class TokenData:
    """Random training windows from train.bin / val.bin, read through a memory map."""

    def __init__(self, data_dir):
        self.dir = Path(data_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.splits = {s: np.memmap(self.dir / f"{s}.bin", dtype=np.uint16, mode="r")
                       for s in ("train", "val")}

    def get_batch(self, split, batch_size, seq_len, device=DEVICE):
        """Return x, y of shape (batch_size, seq_len); y is x shifted left by one token."""
        tokens = self.splits[split]
        starts = torch.randint(len(tokens) - seq_len - 1, (batch_size,))
        rows = [torch.from_numpy(tokens[s : s + seq_len + 1].astype(np.int64)) for s in starts]
        block = torch.stack(rows)
        return block[:, :-1].to(device), block[:, 1:].to(device)
