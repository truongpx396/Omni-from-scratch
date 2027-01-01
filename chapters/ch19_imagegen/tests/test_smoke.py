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
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "real scenes: 100%; a blank image: 52%" in out and "faithfulness: guidance" in out


@pytest.mark.smoke
def test_smoke_config_draws_what_the_caption_says():
    """A short flow-head run already beats a blank image by a wide margin."""
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch19-smoke-test", "train.max_steps=1500", smoke=False)
    assert seconds < 600
    best = int(re.search(r"guidance [\d.]+ (\d+)% \(a blank", out).group(1))
    assert best >= 75, out[-500:]


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
