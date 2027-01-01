"""Smoke tests: the chapter (a scaled-down speedrun) and the solutions run on a CPU."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]


def run(script: str) -> tuple[str, float]:
    """Run a script from the chapter folder in smoke mode; return its output and seconds."""
    env = {**os.environ, "PYTHONUTF8": "1", "OMNI_SMOKE": "1"}
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script], capture_output=True, text=True,
                            encoding="utf-8", env=env, timeout=1200, cwd=CHAPTER_DIR)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_chapter_runs_every_stage_scaled_down():
    """`main.py` runs S0 to S6 with every stage's steps at 1%, then writes a valid report card."""
    out, seconds = run("main.py")
    assert seconds < 900
    assert all(f"  S{k}:" in out for k in range(7)) and "baseline estimate" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
