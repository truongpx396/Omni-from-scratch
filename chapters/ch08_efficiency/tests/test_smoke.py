"""Smoke tests: the chapter, the smoke config and the solutions run on a CPU in < 10 minutes."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]
RUNS = CHAPTER_DIR.parents[1] / "runs"


def run(script: str, *args: str) -> tuple[str, float]:
    """Run a script from the chapter folder; return its output and the seconds it took."""
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, script, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",  # chapters print characters such as ≈; Windows pipes default to cp1252
        env={**os.environ, "PYTHONUTF8": "1", "OMNI_SMOKE": "1"},
        timeout=900,
        cwd=CHAPTER_DIR,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_benchmark_harness_runs_five_steps_per_rung():
    """`summary.py --config configs/smoke.toml` climbs the whole ladder and prints the table."""
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}")
    assert seconds < 600
    assert "| baseline (Chapter 05) |" in out and "1.00x" in out
    assert "| + Muon |" in out


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom, and the equivalence checks print True."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "checkpointing, same gradients: True" in out
    assert "4 x 4 accumulated = 1 x 16: True" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
