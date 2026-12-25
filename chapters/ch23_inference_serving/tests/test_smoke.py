"""Smoke tests: the chapter, `omni quantize`, serving setup, and the solutions run on a CPU."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from omni.cli import main as cli
from omni.core.checkpoint import save_checkpoint
from omni.core.config import load_config

CHAPTER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ch23_tiny import tokenizer  # noqa: E402

CONFIG = """
[run]
name = "tiny"
seed = 0
[model]
arch = "gpt_modern"
pos = "rope"
vocab_size = {vocab}
d_model = 64
n_layers = 1
n_heads = 4
[train]
stage = "sft"
"""


def run(script: str) -> tuple[str, float]:
    """Run a script from the chapter folder in smoke mode; return its output and seconds."""
    env = {**os.environ, "PYTHONUTF8": "1", "OMNI_SMOKE": "1"}
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script], capture_output=True, text=True,
                            encoding="utf-8", env=env, timeout=900, cwd=CHAPTER_DIR)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_quantize_then_evaluate_and_build_the_server(tmp_path):
    from omni.nn.modern.model import ModernConfig, ModernGPT

    tok = tokenizer()
    (tmp_path / "c.toml").write_text(CONFIG.format(vocab=tok.vocab_size), encoding="utf-8")
    cfg = load_config(tmp_path / "c.toml")
    torch.manual_seed(0)
    ckpt = tmp_path / "tiny" / "checkpoints" / "last"
    save_checkpoint(ckpt, ModernGPT(ModernConfig.from_config(cfg)), config=cfg)
    tok.save(ckpt / "tokenizer.json")
    assert cli.main(["quantize", "--ckpt", str(ckpt), "--mode", "int4", "--group", "64"]) == 0
    small = ckpt.with_name("last-int4")
    assert (small / "quant.json").exists()
    assert cli.main(["eval", "--ckpt", str(small), "--tasks", "ifeval-mini", "--n", "2"]) == 0
    pytest.importorskip("fastapi")
    import argparse

    from omni.cli.serve import add_arguments, build
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    app, bundle = build(parser.parse_args(["--ckpt", str(ckpt), "--quant", "int8"]))
    assert bundle.kind == "chat" and any(r.path == "/v1/realtime" for r in app.routes)


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode (it makes quick models if none are saved)."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "batched equals one at a time: True" in out and "same as the target alone: True" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
