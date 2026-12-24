"""Shared fixtures for the Chapter 05 tests."""

import os
import runpy
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def chapter():
    """Every name defined by running main.py top to bottom, from the chapter folder."""
    old_cwd = os.getcwd()
    os.chdir(CHAPTER_DIR)  # like a notebook: relative paths such as configs/smoke.toml work
    try:
        return runpy.run_path(str(CHAPTER_DIR / "main.py"))
    finally:
        os.chdir(old_cwd)


@pytest.fixture
def tiny(tmp_path):
    """A tiny GPT, a tiny token dataset on disk, and a matching config."""
    import numpy as np
    import torch

    from omni.core.config import load_config
    from omni.data.text import TokenData
    from omni.nn.gpt import GPT, GPTConfig

    torch.manual_seed(0)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    pattern = np.tile(np.arange(20, dtype=np.uint16), 200)  # a learnable repeating sequence
    pattern.tofile(data_dir / "train.bin")
    rng.integers(0, 20, 400, dtype=np.uint16).tofile(data_dir / "val.bin")
    (data_dir / "meta.json").write_text('{"vocab_size": 20}', encoding="utf-8")
    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text(
        "[run]\nseed = 0\n[data]\nseq_len = 16\n[model]\nvocab_size = 20\nd_model = 32\n"
        "n_layers = 2\nn_heads = 4\n[train]\nmax_steps = 20\nbatch_size = 4\n"
        "[optim]\nlr = 0.003\nwarmup_steps = 2\n[eval]\nevery_steps = 10\niters = 2\n"
        "[log]\nevery_steps = 100\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    model = GPT(GPTConfig.from_config(cfg))
    return {"cfg": cfg, "model": model, "data": TokenData(data_dir), "dir": tmp_path}
