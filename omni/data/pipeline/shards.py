# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

import json
from pathlib import Path

import numpy as np


def write_shards(token_lists, out_dir, tokens_per_shard=100_000_000, prefix="train"):
    """Stream token lists into out_dir/{prefix}_000.bin, ... (uint16) plus an index file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buffer, files = [], []
    def flush():
        """Write the buffer as the next shard."""
        files.append(f"{prefix}_{len(files):03d}.bin")
        np.array(buffer, dtype=np.uint16).tofile(out_dir / files[-1])
        buffer.clear()
    for ids in token_lists:
        buffer.extend(ids)
        while len(buffer) >= tokens_per_shard:
            rest = buffer[tokens_per_shard:]
            del buffer[tokens_per_shard:]
            flush()
            buffer.extend(rest)
    if buffer:
        flush()
    (out_dir / f"{prefix}_index.json").write_text(json.dumps({"shards": files}), encoding="utf-8")
    return files
