"""Smoke tests: the chapter, a 4-rank simulated run, and the solutions run on a CPU."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]
ROOT = CHAPTER_DIR.parents[1]


def run(command, cwd, smoke=True):
    """Run a command; return its output and the seconds it took."""
    env = {**os.environ, "PYTHONUTF8": "1", **({"OMNI_SMOKE": "1"} if smoke else {})}
    start = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env,
                            timeout=900, cwd=cwd)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_simulated_four_rank_fsdp_training(tmp_path):
    out, seconds = run([sys.executable, "-m", "omni.cli.main", "train", "pretrain", "--config",
                        "chapters/ch10_distributed/configs/smoke.toml", "--simulate", "4",
                        "parallel.strategy=fsdp", "train.max_steps=4", "eval.every_steps=4",
                        f"run.out_dir={tmp_path}"], ROOT)
    assert seconds < 600
    assert len(re.search(r"final loss by rank: \[(.*)\]", out).group(1).split(",")) == 4


@pytest.mark.smoke
def test_chapter_runs():
    out, seconds = run([sys.executable, "main.py"], CHAPTER_DIR)
    assert seconds < 600
    assert "False" not in out.split("ddp: final loss")[0], out[-2000:]
    assert out.count(": True") >= 9  # every check, on 2 ranks in a quick run


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run([sys.executable, "solutions/solutions.py"], CHAPTER_DIR)
    assert "all exercise checks passed" in out
