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
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=900,
        cwd=CHAPTER_DIR,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_smoke_config_cleans_the_sample():
    """`summary.py --config configs/smoke.toml` cleans the 5 MB sample and reports what it removed."""
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch07-smoke-test")
    assert seconds < 600
    assert "kept" in out and "removed" in out
    assert (RUNS / "ch07-smoke-test" / "clean.txt").exists()


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom, and packing matches the unpacked loss."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "packed equals unpacked: True" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
