"""Overfit test: a sweep point memorizes a tiny, repetitive dataset."""

import json
from pathlib import Path

import numpy as np

from omni.core.config import load_config
from omni.data.text import TokenData
from omni.scaling.sweep import run_point


def test_sweep_point_memorizes_a_repeating_sequence(tmp_path):
    pattern = np.tile(np.arange(50, dtype=np.uint16), 400)  # 0, 1, ..., 49, 0, 1, ...
    pattern.tofile(tmp_path / "train.bin")
    pattern[:2000].tofile(tmp_path / "val.bin")
    meta = {"vocab_size": 64, "train_tokens": pattern.size, "val_tokens": 2000}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke.toml",
                      ["sweep.tokens_per_param=20", "eval.iters=5"])
    row = run_point(cfg, TokenData(tmp_path), 32)
    assert row["val_loss"] < 0.1
