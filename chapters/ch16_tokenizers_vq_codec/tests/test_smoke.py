"""Smoke tests: the chapter, the smoke config and the solutions run on a CPU in < 10 minutes."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]
RUNS = CHAPTER_DIR.parents[1] / "runs"


def run(script: str, *args: str, smoke: bool = True) -> tuple[str, float]:
    """Run a script from the chapter folder; return its output and the seconds it took."""
    env = {**os.environ, "PYTHONUTF8": "1", **({"OMNI_SMOKE": "1"} if smoke else {})}
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script, *args], capture_output=True, text=True,
                            encoding="utf-8", env=env, timeout=900, cwd=CHAPTER_DIR)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_smoke_config_trains_a_codec_much_better_than_silence():
    """The full smoke run; it saves the codec that Chapters 17 and 18 load (its default name)."""
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       smoke=False)
    assert seconds < 600
    silence, codec = map(float, re.search(r"silence ([\d.]+), codec ([\d.]+)", out).groups())
    assert codec < silence / 3, out[-500:]


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "levels seen per dimension: [8, 5, 5, 5]" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
