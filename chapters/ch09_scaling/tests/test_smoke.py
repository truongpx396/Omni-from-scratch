"""Smoke tests: a 3-point sweep, the chapter and the solutions run on a CPU in < 10 minutes."""

import json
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
        env={**os.environ, "PYTHONUTF8": "1", "OMNI_SMOKE": "1"},
        timeout=900,
        cwd=CHAPTER_DIR,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout, time.perf_counter() - start


@pytest.mark.smoke
def test_three_point_sweep_fits_and_predicts():
    """`summary.py --config configs/smoke.toml` runs 3 points, writes them, and predicts."""
    out, seconds = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                       "run.name=ch09-smoke-test")
    assert seconds < 600
    rows = (RUNS / "ch09-smoke-test" / "sweep.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(r)["d_model"] for r in rows] == [32, 48, 64]
    assert "predicted loss of a 3x run" in out


@pytest.mark.smoke
def test_fit_reads_finished_sweep_files():
    """`--fit` reads rows instead of training (needs the sweep file from the test above)."""
    sweep = RUNS / "ch09-smoke-test" / "sweep.jsonl"
    if not sweep.exists():
        pytest.skip("run test_three_point_sweep_fits_and_predicts first")
    out, _ = run("summary.py", "--config", "configs/smoke.toml", f"run.out_dir={RUNS}",
                 "--fit", str(sweep), "--predict", "10x")
    assert "predicted loss of a 10x run" in out and "d_model   32" not in out


@pytest.mark.smoke
def test_chapter_runs():
    """`main.py` runs top to bottom in smoke mode."""
    out, seconds = run("main.py")
    assert seconds < 600
    assert "recovered: {'E': 1.8, 'A': 40.0, 'alpha': 0.08}" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    out, _ = run("solutions/solutions.py")
    assert "all exercise checks passed" in out
