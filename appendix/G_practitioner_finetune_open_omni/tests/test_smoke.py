"""Smoke tests for Appendix G: the appendix (needs the Hub and the practitioner group) and its
solutions."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1]


def run(script: str, smoke: bool = True) -> str:
    """Run a script from the appendix folder; return its output."""
    env = {**os.environ, "PYTHONUTF8": "1", **({"OMNI_SMOKE": "1"} if smoke else {})}
    result = subprocess.run([sys.executable, script], capture_output=True, text=True,
                            encoding="utf-8", env=env, timeout=900, cwd=FOLDER)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@pytest.mark.net
@pytest.mark.smoke
def test_appendix_runs_with_a_tiny_random_model():
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    out = run("main.py")
    assert "exact answers" in out and "saved:" in out


@pytest.mark.smoke
def test_solutions_pass_their_own_checks():
    assert "all exercise checks passed" in run("solutions/solutions.py")
