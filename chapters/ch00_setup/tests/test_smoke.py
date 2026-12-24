"""Smoke tests for Chapter 00: the setup checks run quickly and recommend a track."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]


def run(script: str, *args: str) -> tuple[str, float]:
    """Run a script from the chapter folder; return its output and the seconds it took."""
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, script, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",  # chapters print characters such as ≈; Windows pipes default to cp1252
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=300,
        cwd=CHAPTER_DIR,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_summary_runs_doctor_and_recommends_a_track():
    out, seconds = run("summary.py", "--config", "configs/smoke.toml")
    assert seconds < 120
    assert "PyTorch" in out
    assert "Recommended track:" in out


@pytest.mark.smoke
def test_chapter_runs():
    out, _ = run("main.py")
    assert "did you mean" in out
    assert "model.d_model = 64" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
