"""Speedrun report cards: build them from a run folder and validate them.

The schema is `omni/core/schemas/report-card.schema.json`, a copy of
`specs/001-omni-learning-curriculum/contracts/report-card.schema.json`.

Tier limits (spec SC-004):
- baseline: wall_clock_hours ≤ 24 OR cost_usd ≤ 50
- pro: wall_clock_hours ≤ 8 OR cost_usd ≤ 300
"""

import json
import subprocess
from pathlib import Path

import jsonschema

from omni.core.config import config_sha as _config_sha
from omni.core.config import load_config
from omni.core.errors import CheckError

SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "report-card.schema.json"
TIER_LIMITS = {"baseline": (24.0, 50.0), "pro": (8.0, 300.0)}  # (max hours, max US$)


def validate_report(report: dict | str | Path) -> dict:
    """Validate a report card (dict or path). Raises CheckError listing every problem."""
    if not isinstance(report, dict):
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    problems = []
    for err in validator.iter_errors(report):
        if err.validator in ("allOf", "anyOf", "if"):
            continue  # tier limits get a clearer message below
        location = ".".join(str(p) for p in err.absolute_path) or "report"
        problems.append(f"{location}: {err.message}")
    tier = report.get("tier")
    if tier in TIER_LIMITS:
        max_hours, max_usd = TIER_LIMITS[tier]
        hours, usd = report.get("wall_clock_hours"), report.get("cost_usd")
        fast = hours is not None and hours <= max_hours
        cheap = usd is not None and usd <= max_usd
        if not (fast or cheap):
            problems.append(
                f"tier '{tier}' needs wall_clock_hours ≤ {max_hours:g} or cost_usd ≤ {max_usd:g}; "
                f"got {hours} h and US${usd}"
            )
    if problems:
        raise CheckError("invalid report card:\n  " + "\n  ".join(problems))
    return report


def build_report(run_dir: str | Path, **fields) -> dict:
    """Assemble run_dir/report.json from the run's parts, then validate and write it.

    Reads, when present: `config.resolved.toml` (seed, config hash), `stages/*.json` (one per
    stage), and `eval.json` (scores and latency). Keyword arguments fill or override any field.
    """
    from omni.core.device import capabilities, resolve_device  # imported late: needs torch

    run_dir = Path(run_dir)
    report: dict = {
        "schema_version": "1.0",
        "run_id": run_dir.name,
        "from_scratch_mode": "default",
        "git_commit": _git_commit(),
        "stages": [],
    }
    config_path = run_dir / "config.resolved.toml"
    if config_path.exists():
        cfg = load_config(config_path)
        report["seed"] = cfg.run.seed
        report["config_sha"] = _config_sha(cfg)
        report["tier"] = cfg.run.tier
        if cfg.run.from_scratch:
            report["from_scratch_mode"] = "all_from_scratch"
    stage_files = (
        sorted((run_dir / "stages").glob("*.json")) if (run_dir / "stages").exists() else []
    )
    report["stages"] = [json.loads(p.read_text(encoding="utf-8")) for p in stage_files]
    if (run_dir / "eval.json").exists():
        report.update(json.loads((run_dir / "eval.json").read_text(encoding="utf-8")))
    caps = capabilities(resolve_device("auto"))
    report.setdefault(
        "hardware",
        {
            "gpu": caps.name if caps.device == "cuda" else "none",
            "gpu_count": 1 if caps.device == "cuda" else 0,
        },
    )
    report.update({k: v for k, v in fields.items() if v is not None})
    validate_report(report)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "0000000"
