"""Reference checks for Chapter 24: stage configs, the shared tokenizer, reports and the board."""

import json
from pathlib import Path

from omni.speedrun.orchestrate import load_speedrun, write_report
from omni.speedrun.stages import STAGES, stage_config

ROOT = Path(__file__).resolve().parents[3]


def test_stage_configs_take_the_shared_thinker_size_and_scale_steps(tmp_path):
    spec = load_speedrun(ROOT / "speedrun" / "configs" / "smoke.toml")
    s3 = {**spec["stages"]["S3"], "root": str(ROOT)}
    cfg = stage_config(s3, tmp_path, "S3", spec["shared"], scale=0.1)
    assert cfg.model.d_model == 128 and cfg.model.vocab_size == 1024
    assert cfg.train.max_steps == 150 and cfg.run.name == "S3"
    s2 = stage_config({**spec["stages"]["S2"], "root": str(ROOT)}, tmp_path, "S2", spec["shared"])
    assert s2.train.freeze == ["lm"] and len(s2.data.mixture) == 2


def test_stages_run_in_the_documented_order():
    assert list(STAGES) == ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]


def test_the_report_card_holds_every_group_and_validates(tmp_path):
    from omni.core.estimate import HARDWARE

    spec = load_speedrun(ROOT / "speedrun" / "configs" / "smoke.toml")
    scores = {g: {"x": 0.5} for g in ("text", "vision", "omni")}
    scores |= {"speech_in": {"wer": 0.2}, "speech_out": {"quality_proxy": 0.4}}
    outputs = {"S6": {"scores": scores, "latency": {"first_audio_ms": 7.0}}}
    (tmp_path / "stages").mkdir()
    (tmp_path / "stages" / "S1.json").write_text(json.dumps({"id": "S1", "hours": 0.1}))
    report = write_report(tmp_path, spec, outputs, 0.1, HARDWARE["laptop-cpu"])
    assert report["tier"] == "smoke" and report["stages"][0]["id"] == "S1"
    assert report["latency"]["first_audio_ms"] == 7.0 and report["cost_usd"] == 0.0
    assert (tmp_path / "report.json").exists()


def test_leaderboard_renders_entries_by_tier(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import build_leaderboard

    entry = json.loads(json.dumps({
        "schema_version": "1.0", "run_id": "a", "tier": "smoke", "from_scratch_mode": "default",
        "git_commit": "abc1234", "config_sha": "b" * 64, "seed": 0,
        "hardware": {"gpu": "laptop-cpu", "gpu_count": 0}, "wall_clock_hours": 0.4,
        "cost_usd": 0.0, "latency": {"first_audio_ms": 6.0}, "stages": [],
        "scores": {"text": {"t": 0.8}, "vision": {"v": 0.7}, "speech_in": {"wer": 0.1},
                   "speech_out": {"q": 0.5}, "omni": {"o": 0.6}}}))
    (tmp_path / "leaderboard" / "entries").mkdir(parents=True)
    (tmp_path / "leaderboard" / "entries" / "a.json").write_text(json.dumps(entry))
    assert build_leaderboard.main(["--root", str(tmp_path)]) == 0
    board = (tmp_path / "LEADERBOARD.md").read_text()
    assert "## smoke" in board and "| a | default | 0.60 |" in board
    (tmp_path / "leaderboard" / "entries" / "bad.json").write_text("{}")
    assert build_leaderboard.main(["--root", str(tmp_path), "--check"]) == 3
