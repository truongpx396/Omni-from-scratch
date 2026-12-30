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


def ensure_base() -> Path:
    """Train Chapter 20's smoke Thinker (about 3 minutes) unless one is saved in runs/."""
    base = RUNS / "ch20-smoke" / "checkpoints" / "last"
    if not (base / "model.safetensors").exists():
        ch20 = CHAPTER_DIR.parent / "ch20_omni"
        env = {**os.environ, "PYTHONUTF8": "1"}
        subprocess.run([sys.executable, "summary.py", "--config", "configs/smoke.toml",
                        f"run.out_dir={RUNS}"], cwd=ch20, env=env, check=True,
                       capture_output=True, timeout=900)
    return base


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode (it trains a quick Thinker if none is saved)."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "fine-tuned in" in out and "greedy" in out


@pytest.mark.smoke
def test_smoke_config_follows_omni_instructions():
    """From Chapter 20's Thinker, the smoke config answers questions in the chat format."""
    base = ensure_base()
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch21-smoke-test", f"train.init_from={base}", smoke=False)
    assert seconds < 600
    scores = {k: int(v) / 100 for k, v in re.findall(r"'(\w+)': '(\d+)%'", out)}
    assert scores["text"] >= 0.7 and scores["safety"] >= 0.55 and scores["image"] >= 0.3, scores  # safety starts at 0.5


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
