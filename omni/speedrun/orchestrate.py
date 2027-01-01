# GENERATED from chapters/ch24_capstone/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch24_capstone (see its README for the explanation)."""

import hashlib
import json
import time
import tomllib
from pathlib import Path

from omni.core.paths import REPO_ROOT
from omni.speedrun.stages import STAGES

ROOT = REPO_ROOT


def load_speedrun(path):
    """A speedrun config as a dict; `extends` merges a base file (one level), stage by stage."""
    path = Path(path)
    with open(path, "rb") as f:
        spec = tomllib.load(f)
    if "extends" in spec:
        base = load_speedrun(path.parent / spec.pop("extends"))
        for key in ("stages", "addons"):
            merged = {k: dict(v) for k, v in base.get(key, {}).items()}
            for name, part in spec.get(key, {}).items():
                merged[name] = {**merged.get(name, {}), **part}
            spec[key] = merged
        spec = {**base, **spec, "speedrun": {**base["speedrun"], **spec.get("speedrun", {})}}
    spec["sha"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return spec


def plan(start_from=None):
    """The stage ids to run, in order: all of them, or from start_from on."""
    ids = list(STAGES)
    return ids[ids.index(start_from):] if start_from else ids


def run_speedrun(config, out_dir="runs", run_id=None, addons=(), scale=1.0, start_from=None,
                 init=None, from_scratch=False):
    """Run (or resume) a speedrun; returns the report card (also written to report.json)."""
    from omni.core.estimate import HARDWARE

    spec = load_speedrun(config)
    meta = spec["speedrun"]
    run_dir = Path(out_dir).resolve() / (run_id or f"speedrun-{meta['tier']}")
    (run_dir / "stages").mkdir(parents=True, exist_ok=True)
    state_file = run_dir / "outputs.json"
    outputs = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    if start_from:  # begin later, from a published checkpoint of the stage before
        before = list(STAGES)[list(STAGES).index(start_from) - 1]
        outputs[before] = str(fetch_if_artifact(init))
    for sid in plan(start_from) + list(addons):
        record = run_dir / "stages" / f"{sid}.json"
        if record.exists() and sid in outputs:
            continue  # finished before a restart
        stage = {**spec["addons"][sid], "root": str(ROOT)} if sid in addons else {
            **spec["stages"][sid], "root": str(ROOT)}
        start = time.perf_counter()
        outputs[sid], loss = ADDONS[sid](run_dir, stage, outputs, spec["shared"], scale) \
            if sid in addons else STAGES[sid](run_dir, stage, outputs, spec["shared"], scale)
        hours = (time.perf_counter() - start) / 3600
        record.write_text(json.dumps({"id": sid, "hours": hours, **(
            {"final_loss": loss} if loss is not None else {})}), encoding="utf-8")
        state_file.write_text(json.dumps(outputs, indent=1), encoding="utf-8")
    hours = sum(json.loads(p.read_text())["hours"] for p in (run_dir / "stages").glob("*.json"))
    return write_report(run_dir, spec, outputs, hours, HARDWARE[meta["hardware"]], addons,
                        from_scratch)


def fetch_if_artifact(spec):
    """A local checkpoint folder from 'artifact:<id>' (downloaded and verified) or a path."""
    if str(spec).startswith("artifact:"):
        from omni.core.artifacts import fetch
        return fetch(str(spec).removeprefix("artifact:"))
    return Path(spec)


def write_report(run_dir, spec, outputs, hours, hardware, addons=(), from_scratch=False):
    """The validated report card of a finished speedrun, written to run_dir/report.json."""
    from omni.core.report import build_report

    meta, evaluation = spec["speedrun"], outputs["S6"]
    scores = {**evaluation["scores"], **outputs.get("imagegen_scores", {})}
    return build_report(
        run_dir, tier=meta["tier"], seed=meta.get("seed", 0), config_sha=spec["sha"],
        from_scratch_mode="all_from_scratch" if from_scratch else "default",
        addons=list(addons), wall_clock_hours=hours,
        cost_usd=round(hours * hardware.usd_per_hour, 4),
        pricing_source="docs/hardware-and-cost.md (December 2026)",
        hardware={"gpu": meta["hardware"], "gpu_count": meta.get("gpu_count", 0)},
        scores=scores, latency={**evaluation["latency"], "measured_on": meta["hardware"]})


def addon_imagegen(run_dir, spec, outputs, shared, scale):
    """Chapter 19's caption-to-image flow head; its faithfulness joins the report card."""
    import numpy as np
    import torch

    from omni.data.multimodal.image_text import make_scene
    from omni.imagegen.faithfulness import faithfulness
    from omni.imagegen.flow_head import train_imagegen
    from omni.imagegen.sampler import generate_images
    from omni.speedrun.stages import checkpoint, stage_config

    cfg = stage_config(spec, run_dir, "imagegen", [], (), scale)
    model, tok, summary = train_imagegen(cfg)
    tests = [make_scene(10**7 + 5000 + i) for i in range(32)]
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(s["caption"])) for s in tests],
                                          batch_first=True, padding_value=tok.special["<|pad|>"])
    images = generate_images(model.eval(), ids, cfg.imagegen.sampling_steps, cfg.imagegen.cfg_scale,
                             torch.Generator().manual_seed(0))
    outputs["imagegen_scores"] = {"imagegen": {"faithfulness": float(np.mean(
        [faithfulness(im, s["caption"]) for im, s in zip(images, tests, strict=True)]))}}
    return str(checkpoint(run_dir, "imagegen")), summary["final_loss"]


def addon_duplex(run_dir, spec, outputs, shared, scale):
    """Chapter 18's full-duplex model, on the codec that stage S5 trained."""
    from omni.audio.duplex import train_duplex
    from omni.audio.talker import load_codec
    from omni.speedrun.stages import checkpoint, stage_config

    extra = [f"talker.codec=scratch:{checkpoint(run_dir, 'S5-codec')}"]
    cfg = stage_config(spec, run_dir, "duplex", [], extra, scale)
    summary = train_duplex(cfg, load_codec(cfg.talker.codec, cfg).eval())[-1]
    return str(checkpoint(run_dir, "duplex")), summary["final_loss"]


ADDONS = {"imagegen": addon_imagegen, "duplex": addon_duplex}
