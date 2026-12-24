"""Smoke tests: the chapter and the smoke config run on a CPU in < 10 minutes, and learn."""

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
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=900,
        cwd=CHAPTER_DIR,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_smoke_config_learns_under_ten_minutes():
    """`summary.py --config configs/smoke.toml`: < 10 min on CPU, loss drops by at least 30%."""
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch05-smoke-test")
    assert seconds < 600
    drop = float(out.split("dropped ")[1].split("%")[0])
    assert drop >= 30
    assert (RUNS / "ch05-smoke-test" / "checkpoints" / "last" / "tokenizer.json").exists()


@pytest.mark.smoke
def test_chapter_runs():
    out, seconds = run("main.py")
    assert seconds < 600
    assert "by hand: [0.357, 2.303]" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
