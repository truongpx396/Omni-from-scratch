"""Smoke tests: the chapter, the smoke config and the solutions run on a CPU in < 10 minutes."""

import json
import os
import re
import subprocess
import sys
import time
import tomllib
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


def ensure_codec() -> None:
    """Train Chapter 16's smoke codec (about a minute) unless a finished one is saved in runs/."""
    ch16 = CHAPTER_DIR.parent / "ch16_tokenizers_vq_codec"
    with open(ch16 / "configs" / "smoke.toml", "rb") as f:
        steps = tomllib.load(f)["train"]["max_steps"]
    state = RUNS / "ch16-codec-smoke" / "checkpoints" / "last" / "state.json"
    if state.exists() and json.loads(state.read_text(encoding="utf-8"))["step"] >= steps:
        return
    env = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run([sys.executable, "summary.py", "--config", "configs/smoke.toml",
                    f"run.out_dir={RUNS}"], cwd=ch16, env=env, check=True, capture_output=True,
                   timeout=900)


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode (it trains a codec first if none is saved)."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "round trip exact: True" in out


@pytest.mark.smoke
def test_smoke_config_speaks_held_out_answers():
    """With Chapter 16's smoke codec, the smoke config learns to speak."""
    ensure_codec()
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch17-smoke-test", smoke=False)
    assert seconds < 600
    exact = int(re.search(r"frame-exact (\d+)%", out).group(1))
    assert exact >= 70, out[-500:]


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
