"""Smoke tests: the chapter and its summary run end to end on a CPU in under 10 minutes."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]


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
def test_main_runs():
    """main.py runs top to bottom."""
    run("main.py")


@pytest.mark.smoke
def test_summary_runs_with_smoke_config():
    """summary.py --config configs/smoke.toml runs (the chapter-anatomy contract)."""
    assert "smoke run" in run("summary.py", "--config", "configs/smoke.toml")
