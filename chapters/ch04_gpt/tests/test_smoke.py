"""Smoke tests: forward, generation and sampling rules on a tiny random model; scripts run."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from omni.nn.gpt import GPT, GPTConfig
from omni.nn.sampling import generate, sample_next

CHAPTER_DIR = Path(__file__).resolve().parents[1]


def tiny():
    """A tiny random GPT."""
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=2, n_heads=4)).eval()


def test_forward_shapes_and_loss():
    model = tiny()
    idx = torch.randint(0, 64, (3, 10))
    logits, loss = model(idx, torch.randint(0, 64, (3, 10)))
    assert logits.shape == (3, 10, 64)
    assert abs(loss.item() - torch.log(torch.tensor(64.0)).item()) < 0.5  # about ln(vocab)


def test_generate_extends_and_crops_context():
    model = tiny()
    out = generate(model, torch.zeros(2, 1, dtype=torch.long), max_new_tokens=30, temperature=1.0)
    assert out.shape == (2, 31)  # longer than seq_len=16: the context is cropped internally


def test_greedy_picks_the_largest_logit():
    logits = torch.tensor([[0.1, 3.0, -1.0, 2.9]])
    assert sample_next(logits, temperature=0.0).item() == 1


def test_top_k_only_samples_from_the_k_largest():
    logits = torch.tensor([[5.0, 4.0, 0.0, -1.0, 3.0]])
    g = torch.Generator().manual_seed(0)
    picks = {sample_next(logits, top_k=2, generator=g).item() for _ in range(200)}
    assert picks == {0, 1}


def test_top_p_keeps_the_smallest_set_reaching_p():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    g = torch.Generator().manual_seed(0)
    picks = {sample_next(probs.log(), top_p=0.75, generator=g).item() for _ in range(300)}
    assert picks == {0, 1}  # 0.5 + 0.3 = 0.8 >= 0.75, so token 2 and 3 are never drawn


def run(script: str, *args: str) -> str:
    """Run a script from the chapter folder; return its output."""
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, script, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",  # chapters print characters such as ≈; Windows pipes default to cp1252
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=600,
        cwd=CHAPTER_DIR,
    )
    assert result.returncode == 0, result.stderr
    assert time.perf_counter() - start < 600
    return result.stdout


@pytest.mark.smoke
def test_chapter_runs():
    assert "parameters match the formula: True" in run("main.py")


@pytest.mark.smoke
def test_summary_runs_with_smoke_config():
    out = run("summary.py", "--config", "configs/smoke.toml")
    assert "parameters:" in out and "sample:" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    assert "all exercise checks passed" in run("solutions/solutions.py")
