"""Smoke tests: the chapter and the smoke config run on a CPU in < 10 minutes, and learn."""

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
def test_smoke_config_learns_under_ten_minutes():
    """`summary.py --config configs/smoke.toml`: < 10 min on CPU, loss drops by at least 30%."""
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch05-smoke-test")
    assert seconds < 600
    drop = float(out.split("dropped ")[1].split("%")[0])
    assert drop >= 30
    assert (RUNS / "ch05-smoke-test" / "checkpoints" / "last" / "tokenizer.json").exists()


@pytest.mark.smoke
def test_chapter_runs():
    out, seconds = run("main.py")
    assert seconds < 600
    assert "by hand: [0.357, 2.303]" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out


@pytest.mark.smoke
def test_summary_resumes_a_stopped_run(tmp_path):
    """`summary.py --resume auto` continues from the last checkpoint instead of starting over."""
    common = ["--config", "configs/smoke.toml", f"run.out_dir={tmp_path}", "run.name=resume-test",
              "eval.every_steps=20", "eval.iters=2"]
    run("summary.py", *common, "train.max_steps=40")
    out, _ = run("summary.py", *common, "train.max_steps=60", "--resume", "auto")
    assert "resume: " in out and "checkpoints/last" in out.replace("\\", "/")
    log = (tmp_path / "resume-test" / "log.jsonl").read_text(encoding="utf-8")
    steps = [int(line.split('"step": ')[1].split(",")[0]) for line in log.splitlines()
             if '"step": ' in line]
    assert steps[-1] == 60 and steps.count(41) == 1  # 41 to 60 were added, not steps 1 to 20 again
