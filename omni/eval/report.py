# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

import json
from pathlib import Path

GROUPS = ("text", "vision", "speech_in", "speech_out", "omni")


def eval_card(results, latency=None):
    """{"scores": {group: {metric: value}}, "latency": {...}} from run_tasks results."""
    scores = {group: {} for group in GROUPS}
    for result in results.values():
        if "scores" in result:
            scores[result["group"]].update(result["scores"])
    card = {"scores": scores, "latency": {"first_audio_ms": None, **(latency or {})}}
    return card


def markdown_table(results):
    """A table of every task: its metrics, or why it was skipped."""
    rows = ["| Task | Result | Seconds |", "|---|---|---|"]
    for name, result in results.items():
        if "skipped" in result:
            rows.append(f"| {name} | skipped: {result['skipped']} | |")
        else:
            shown = ", ".join(f"{k} {v:.3f}" for k, v in result["scores"].items())
            rows.append(f"| {name} | {shown} | {result['seconds']:.1f} |")
    return "\n".join(rows)


def write_reports(results, out_dir, latency=None):
    """Write eval.json and report.md to out_dir; return the eval card."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    card = eval_card(results, latency)
    (out_dir / "eval.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(markdown_table(results) + "\n", encoding="utf-8")
    return card


def full_report(card, run_dir, **fields):
    """A schema-checked report.json in run_dir, from an eval card plus any extra fields."""
    from omni.core.report import build_report

    run_dir = Path(run_dir)
    (run_dir / "eval.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    latency = {k: v for k, v in card["latency"].items() if v is not None}
    if "first_audio_ms" not in latency:
        raise ValueError("report.json needs latency.first_audio_ms: evaluate a speaking model")
    defaults = {"tier": "custom", "seed": 0, "config_sha": "0" * 64, "wall_clock_hours": 0.0,
                "latency": latency}
    return build_report(run_dir, **{**defaults, **fields})
