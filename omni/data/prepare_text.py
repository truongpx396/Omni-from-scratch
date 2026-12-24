# GENERATED from chapters/ch05_pretraining/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch05_pretraining (see its README for the explanation)."""

import json
from pathlib import Path

import numpy as np


def prepare_shards(text, tokenizer, out_dir, val_fraction=0.01, separator="\n<|eos|>\n"):
    """Tokenize documents into out_dir/train.bin and val.bin (uint16) plus meta.json."""
    assert tokenizer.vocab_size < 2**16, "uint16 shards need a vocabulary below 65,536"
    eos = tokenizer.special["<|eos|>"]
    ids = []
    for doc in text.split(separator):
        if doc.strip():
            ids.extend(tokenizer.encode(doc.strip()))
            ids.append(eos)
    tokens = np.array(ids, dtype=np.uint16)
    n_val = max(1, int(len(tokens) * val_fraction))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens[:-n_val].tofile(out_dir / "train.bin")
    tokens[-n_val:].tofile(out_dir / "val.bin")
    meta = {"vocab_size": tokenizer.vocab_size, "train_tokens": len(tokens) - n_val,
            "val_tokens": n_val}
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta
