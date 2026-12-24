"""Tests for omni.core.report (task T014)."""

import copy
import json

import pytest

from omni.core.errors import CheckError
from omni.core.report import SCHEMA_PATH, build_report, validate_report

VALID = {
    "schema_version": "1.0",
    "run_id": "speedrun-20261224-120000",
    "tier": "baseline",
    "from_scratch_mode": "default",
    "git_commit": "b89a94f",
    "config_sha": "a" * 64,
    "seed": 1337,
    "hardware": {"gpu": "RTX 4090", "gpu_count": 1, "gpu_memory_gb": 24},
    "wall_clock_hours": 20.5,
    "cost_usd": 12.0,
    "scores": {
        "text": {"core_mini": 0.31},
        "vision": {"vqa_mini": 0.42},
        "speech_in": {"wer": 0.12},
        "speech_out": {"asr_wer": 0.18},
        "omni": {"avqa_mini": 0.35},
    },
    "latency": {"first_audio_ms": 640},
    "stages": [{"id": "S1", "hours": 10.0}],
}


def test_schema_file_is_packaged():
    assert SCHEMA_PATH.exists()
    json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def test_valid_report_passes():
    validate_report(VALID)


@pytest.mark.parametrize("field", ["config_sha", "git_commit"])
def test_missing_provenance_is_rejected(field):
    report = copy.deepcopy(VALID)
    del report[field]
    with pytest.raises(CheckError, match=field):
        validate_report(report)


def test_baseline_tier_limits():
    over = copy.deepcopy(VALID) | {"wall_clock_hours": 30.0, "cost_usd": 80.0}
    with pytest.raises(CheckError, match="baseline"):
        validate_report(over)
    cheap_but_slow = copy.deepcopy(VALID) | {"wall_clock_hours": 30.0, "cost_usd": 40.0}
    validate_report(cheap_but_slow)  # "≤ 24 h OR ≤ US$50"


def test_pro_tier_limits():
    pro = copy.deepcopy(VALID) | {"tier": "pro", "wall_clock_hours": 9.0, "cost_usd": 350.0}
    with pytest.raises(CheckError, match="pro"):
        validate_report(pro)
    validate_report(pro | {"wall_clock_hours": 7.5})


def test_validate_accepts_a_path(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(VALID), encoding="utf-8")
    validate_report(path)


def test_build_report_merges_parts(tmp_path):
    run = tmp_path / "run"
    (run / "stages").mkdir(parents=True)
    (run / "config.resolved.toml").write_text("[run]\nseed = 7\n", encoding="utf-8")
    (run / "stages" / "S1.json").write_text(
        json.dumps({"id": "S1", "hours": 2.0}), encoding="utf-8"
    )
    (run / "eval.json").write_text(
        json.dumps({"scores": VALID["scores"], "latency": VALID["latency"]}), encoding="utf-8"
    )
    report = build_report(run, tier="smoke", git_commit="abcdef1", wall_clock_hours=0.4)
    assert report["seed"] == 7
    assert len(report["config_sha"]) == 64
    assert report["stages"][0]["id"] == "S1"
    assert (run / "report.json").exists()
    validate_report(run / "report.json")
