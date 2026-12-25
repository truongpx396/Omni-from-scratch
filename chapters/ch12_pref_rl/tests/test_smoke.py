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
ROOT = CHAPTER_DIR.parents[1]
RUNS = ROOT / "runs"


def run(script: str, *args: str, smoke: bool = True) -> tuple[str, float]:
    """Run a script from the chapter folder; return its output and the seconds it took."""
    env = {**os.environ, "PYTHONUTF8": "1", **({"OMNI_SMOKE": "1"} if smoke else {})}
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script, *args], capture_output=True, text=True,
                            encoding="utf-8", env=env, timeout=900, cwd=CHAPTER_DIR)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


def ensure(stage: str, config: str) -> None:
    """Run `omni train <stage> --config <config>` unless its run in runs/ has finished."""
    with open(ROOT / config, "rb") as f:
        settings = tomllib.load(f)
    state = RUNS / settings["run"]["name"] / "checkpoints" / "last" / "state.json"
    if state.exists() and json.loads(state.read_text(encoding="utf-8"))["step"] >= settings[
            "train"]["max_steps"]:
        return
    env = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run([sys.executable, "-m", "omni.cli.main", "train", stage, "--config", config,
                    f"run.out_dir={RUNS}"], cwd=ROOT, env=env, check=True, capture_output=True,
                   timeout=900)


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode (it makes quick earlier models if none exist)."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "careless reward 1.0, strict reward 0.0" in out


@pytest.mark.smoke
def test_smoke_config_improves_math_accuracy():
    """From the warmed-up model (made first if missing), GRPO raises sampled accuracy."""
    ensure("pretrain-modern", "chapters/ch06_modern_arch/configs/smoke.toml")
    ensure("sft", "chapters/ch11_sft_lora/configs/smoke.toml")
    ensure("sft", "chapters/ch12_pref_rl/configs/sft_smoke.toml")
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch12-smoke-test", smoke=False)
    assert seconds < 600
    before, after = map(int, re.search(r"sampled accuracy (\d+)% -> (\d+)%", out).groups())
    assert after >= before + 3, out[-500:]


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
