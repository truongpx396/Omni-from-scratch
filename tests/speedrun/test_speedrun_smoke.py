"""The whole smoke tier (task T168): stages S0 to S6 on a CPU in under 30 minutes, ending in a valid
report card with all five score groups and the first-audio latency. Marked slow: it runs weekly."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from omni.core.report import validate_report

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_smoke_tier_runs_end_to_end(tmp_path):
    start = time.perf_counter()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "omni.cli.main",
            "speedrun",
            "--tier",
            "smoke",
            "--out",
            str(tmp_path),
            "--run-id",
            "smoke-test",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=3600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert time.perf_counter() - start < 30 * 60
    report = validate_report(json.loads((tmp_path / "smoke-test" / "report.json").read_text()))
    assert set(report["scores"]) >= {"text", "vision", "speech_in", "speech_out", "omni"}
    assert report["latency"]["first_audio_ms"] > 0
    assert [s["id"] for s in report["stages"]] == ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]
