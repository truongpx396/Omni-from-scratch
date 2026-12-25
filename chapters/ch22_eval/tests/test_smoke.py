"""Smoke tests: `omni eval` on tiny random checkpoints, the chapter, and the solutions."""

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
from omni.tokenizers.bpe import BPETokenizer

CHAPTER_DIR = Path(__file__).resolve().parents[1]

CONFIG = """
[run]
name = "tiny"
seed = 0
[model]
arch = "gpt_modern"
pos = "rope"
vocab_size = {vocab}
d_model = 32
n_layers = 1
n_heads = 4
{extra}
"""
VISION = '[vision]\nencoder = "scratch"\nimage_size = 32\npatch_size = 8\nwidth = 32\nlayers = 1\n' \
         "heads = 2\n"


def save_tiny(tmp_path, name, vision=False):
    """A random tiny text or image checkpoint with its tokenizer."""
    tok = BPETokenizer.train("how many shapes are there? two caption: a red circle " * 5, 300)
    path = tmp_path / f"{name}.toml"
    path.write_text(CONFIG.format(vocab=tok.vocab_size, extra=VISION if vision else ""),
                    encoding="utf-8")
    cfg = load_config(path)
    torch.manual_seed(0)
    if vision:
        from omni.vision.vlm import build_vlm
        model = build_vlm(cfg, tok, pretrained=False)
    else:
        from omni.nn.modern.model import ModernConfig, ModernGPT
        model = ModernGPT(ModernConfig.from_config(cfg))
    folder = tmp_path / name / "checkpoints" / "last"
    save_checkpoint(folder, model, config=cfg)
    tok.save(folder / "tokenizer.json")
    return folder


@pytest.mark.smoke
def test_omni_eval_on_tiny_random_checkpoints(tmp_path, capsys):
    start = time.perf_counter()
    for name, vision in (("text", False), ("image", True)):
        ckpt = save_tiny(tmp_path, name, vision)
        assert cli.main(["eval", "--ckpt", str(ckpt), "--tasks", "core-mini,vqa-mini",
                         "--n", "2"]) == 0
        out = capsys.readouterr().out
        report = (tmp_path / name / "eval" / "report.md").read_text(encoding="utf-8")
        assert (tmp_path / name / "eval" / "eval.json").exists()
        if vision:
            assert "vqa_mini" in report and "skipped" in report  # core-mini needs a text model
        else:
            assert "core_mini" in report and "skipped: needs a image model" in out
    assert time.perf_counter() - start < 300


def run(script: str) -> tuple[str, float]:
    """Run a script from the chapter folder in smoke mode; return its output and seconds."""
    env = {**os.environ, "PYTHONUTF8": "1", "OMNI_SMOKE": "1"}
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script], capture_output=True, text=True,
                            encoding="utf-8", env=env, timeout=900, cwd=CHAPTER_DIR)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode (it makes quick models if none are saved)."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "endless loop: passes False" in out and "after planting a leak" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
