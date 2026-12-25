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


def ensure_base() -> None:
    """Train Chapter 06's smoke model (about 2 minutes) unless a finished one is saved in runs/."""
    ch06 = CHAPTER_DIR.parent / "ch06_modern_arch"
    with open(ch06 / "configs" / "smoke.toml", "rb") as f:
        steps = tomllib.load(f)["train"]["max_steps"]
    state = RUNS / "ch06-smoke" / "checkpoints" / "last" / "state.json"
    if state.exists() and json.loads(state.read_text(encoding="utf-8"))["step"] >= steps:
        return
    env = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run([sys.executable, "-m", "omni.cli.main", "train", "pretrain-modern", "--config",
                    "chapters/ch06_modern_arch/configs/smoke.toml", f"run.out_dir={RUNS}"],
                   cwd=CHAPTER_DIR.parents[1], env=env, check=True, capture_output=True,
                   timeout=900)


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode (it trains a quick base model if none is saved)."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "round trip exact: True" in out and "merged equals separate: True" in out


@pytest.mark.smoke
def test_smoke_config_teaches_the_base_model_to_follow_instructions():
    """From Chapter 06's smoke model, the smoke config lifts the score from about 0% to 60%+."""
    ensure_base()
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch11-smoke-test", smoke=False)
    assert seconds < 600
    before, after = map(int, re.search(r"base (\d+)% -> fine-tuned (\d+)%", out).groups())
    assert before <= 10 and after >= 60, out[-500:]


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
