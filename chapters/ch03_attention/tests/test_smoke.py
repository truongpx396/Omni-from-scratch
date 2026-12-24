"""Smoke tests: the chapter and its solutions run end to end, fast, on a CPU."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]


def run(script: Path, *args: str) -> tuple[str, float]:
    """Run a script in a fresh interpreter; return its stdout and the seconds it took."""
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",  # chapters print characters such as ≈; Windows pipes default to cp1252
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=600,
        cwd=CHAPTER_DIR,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_chapter_runs_under_ten_minutes():
    """main.py runs top to bottom on CPU in < 10 minutes and prints its key checks."""
    out, seconds = run(CHAPTER_DIR / "main.py")
    assert seconds < 600
    assert "first 4 outputs unchanged: True" in out
    assert "same answer: True" in out
    diff = float(out.split("max difference vs PyTorch:")[1].split()[0])
    assert diff < 1e-5


@pytest.mark.smoke
def test_summary_runs_with_smoke_config():
    """`summary.py --config configs/smoke.toml` runs the chapter's key checks (contract)."""
    out, seconds = run(CHAPTER_DIR / "summary.py", "--config", "configs/smoke.toml")
    assert seconds < 600
    assert "first 9 outputs unchanged: True" in out
    assert float(out.split("max difference vs PyTorch:")[1].split()[0]) < 1e-5


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    """The worked solutions run and pass the exercise checks."""
    out, _ = run(CHAPTER_DIR / "solutions" / "solutions.py")
    assert "all exercise checks passed" in out
