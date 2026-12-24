"""Smoke tests for Appendix A: the primer, its summary and its solutions run quickly."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1]


def run(script: str, *args: str) -> str:
    """Run a script from the appendix folder; return its output."""
    result = subprocess.run(
        [sys.executable, script, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",  # chapters print characters such as ≈; Windows pipes default to cp1252
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=300,
        cwd=FOLDER,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@pytest.mark.smoke
def test_primer_runs():
    assert "loaded weights equal the originals: True" in run("main.py")


@pytest.mark.smoke
def test_summary_learns_to_add():
    out = run("summary.py", "--config", "configs/smoke.toml")
    assert abs(float(out.split("1 + 2 = ")[1]) - 3.0) < 0.2


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    assert "all exercise checks passed" in run("solutions/solutions.py")
