"""Speedrun configs (task T169): they load, from-scratch reuses nothing, budgets fit, runs resume,
and `omni submit` refuses incomplete or over-budget report cards."""

import json
import tomllib
from pathlib import Path

import pytest

from omni.cli import submit
from omni.core.artifacts import load_manifest
from omni.core.config import load_config
from omni.core.errors import CheckError
from omni.core.estimate import estimate
from omni.speedrun import orchestrate
from omni.speedrun.orchestrate import load_speedrun, plan

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted((ROOT / "speedrun" / "configs").glob("*.toml"))
LIMITS = {"baseline": (24.0, 50.0), "pro": (8.0, 300.0)}


def stage_configs(spec):
    """(stage id, loaded chapter config) for every stage that names one."""
    for sid, stage in {**spec["stages"], **spec.get("addons", {})}.items():
        if "config" in stage:
            shared = spec["shared"] if sid in ("S1", "S2", "S3", "S4") else []
            yield sid, load_config(ROOT / stage["config"], [*shared, *stage.get("overrides", [])])


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_speedrun_config_and_its_stage_configs_load(path):
    spec = load_speedrun(path)
    assert spec["speedrun"]["tier"] in ("smoke", "baseline", "pro") and spec["sha"]
    assert list(spec["stages"]) == list(orchestrate.STAGES)
    assert len(list(stage_configs(spec))) >= 5


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_stages_s1_to_s4_build_the_same_language_model(path):
    """Each stage loads the one before it, so all four must describe one architecture."""
    from omni.nn.modern.model import ModernConfig

    spec = load_speedrun(path)
    shapes = {
        sid: ModernConfig.from_config(cfg)
        for sid, cfg in stage_configs(spec)
        if sid in ("S1", "S2", "S3", "S4")
    }
    for sid, c in shapes.items():
        c.seq_len = 0  # each stage may use its own context length
        assert c == shapes["S1"], f"{path.stem}: {sid} differs from S1"


def test_all_from_scratch_uses_no_reused_component():
    spec = load_speedrun(ROOT / "speedrun" / "configs" / "all_from_scratch.toml")
    for sid, cfg in stage_configs(spec):
        if sid in ("S2", "S3", "S5"):
            values = [cfg.vision.encoder, cfg.audio.encoder, cfg.talker.codec]
            assert not any(str(v).startswith("reused:") for v in values if v), (sid, values)


@pytest.mark.parametrize("tier", ["baseline", "pro"])
def test_estimates_fit_the_tier_limits(tier):
    spec = load_speedrun(ROOT / "speedrun" / "configs" / f"{tier}.toml")
    meta = spec["speedrun"]
    hours = cost = 0.0
    for _, cfg in stage_configs(spec):
        e = estimate(cfg, meta["hardware"])
        hours += e["minutes"] / 60 / max(1, meta["gpu_count"])
        cost += e["cost_usd"]
    max_hours, max_usd = LIMITS[tier]
    assert hours <= max_hours or cost <= max_usd, (hours, cost)


def test_every_stage_can_start_from_a_published_checkpoint():
    manifest = load_manifest()
    stages = list(orchestrate.STAGES)
    for tier in ("baseline", "pro"):
        for k in range(1, 7):
            assert plan(stages[k]) == stages[k:]
            assert f"speedrun/{tier}/{stages[k - 1]}" in manifest  # what --init would fetch
    assert plan() == stages


def test_a_stopped_run_resumes_and_writes_a_valid_report(tmp_path, monkeypatch):
    calls = []

    def fake(sid):
        """A stage that records its call and returns a path (S6: report card scores)."""

        def stage(run_dir, spec, outputs, shared, scale):
            calls.append(sid)
            if sid == "S6":
                scores = {g: {"x": 0.5} for g in ("text", "vision", "omni")}
                scores |= {"speech_in": {"wer": 0.1}, "speech_out": {"quality_proxy": 0.5}}
                return {"scores": scores, "latency": {"first_audio_ms": 5.0}}, None
            return f"{run_dir}/{sid}", 1.0

        return stage

    monkeypatch.setattr(orchestrate, "STAGES", {s: fake(s) for s in orchestrate.STAGES})
    config = ROOT / "speedrun" / "configs" / "smoke.toml"
    (tmp_path / "speedrun-smoke" / "stages").mkdir(parents=True)
    report = orchestrate.run_speedrun(config, tmp_path)
    assert calls == list(orchestrate.STAGES) and report["tier"] == "smoke"
    calls.clear()
    orchestrate.run_speedrun(config, tmp_path)  # everything finished: nothing reruns
    assert calls == []
    assert json.loads((tmp_path / "speedrun-smoke" / "report.json").read_text())["run_id"]


def test_submit_rejects_incomplete_or_over_budget_reports(tmp_path):
    good = {
        "schema_version": "1.0",
        "run_id": "r",
        "tier": "baseline",
        "from_scratch_mode": "default",
        "git_commit": "abc1234",
        "config_sha": "a" * 64,
        "seed": 0,
        "hardware": {"gpu": "rtx4090-24gb", "gpu_count": 1},
        "wall_clock_hours": 20.0,
        "cost_usd": 8.0,
        "scores": {"text": {}, "vision": {}, "speech_in": {}, "speech_out": {}, "omni": {}},
        "latency": {"first_audio_ms": 500.0},
        "stages": [],
    }
    assert submit.check_entry(dict(good))["run_id"] == "r"
    for broken in (
        {**good, "config_sha": "0" * 64},
        {k: v for k, v in good.items() if k != "git_commit"},
        {**good, "wall_clock_hours": 30.0, "cost_usd": 80.0},
    ):
        with pytest.raises(CheckError):
            submit.check_entry(broken)


def test_speedrun_configs_are_plain_toml_with_shared_settings():
    for path in CONFIGS:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        assert "shared" in raw or "extends" in raw
