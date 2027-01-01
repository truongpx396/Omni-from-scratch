"""`omni submit runs/<id>/report.json`: validate a report card and add it to the leaderboard.

The report must pass the schema and its tier's limits, and name the git commit and config hash
that produced it. The entry is written to `leaderboard/entries/<run_id>.json`.
"""

import json
from pathlib import Path

from omni.core.errors import CheckError

ROOT = Path(__file__).resolve().parents[2]


def add_arguments(parser) -> None:
    """Options of `omni submit`."""
    parser.add_argument("report", help="a report.json written by omni speedrun")
    parser.add_argument(
        "--entries",
        default=str(ROOT / "leaderboard" / "entries"),
        help="the leaderboard entries folder",
    )


def check_entry(report: dict) -> dict:
    """Validate a report card for the leaderboard; raises CheckError on any problem."""
    from omni.core.report import validate_report

    report = validate_report(report)  # schema and tier limits
    for key in ("git_commit", "config_sha"):
        if not report.get(key) or set(report[key]) == {"0"}:
            raise CheckError(f"invalid report card: {key} is missing; it must say what ran")
    return report


def run(args) -> int:
    """Validate the report and write the leaderboard entry."""
    report = check_entry(json.loads(Path(args.report).read_text(encoding="utf-8")))
    entries = Path(args.entries)
    entries.mkdir(parents=True, exist_ok=True)
    path = entries / f"{report['run_id']}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"leaderboard entry written: {path}. Open a pull request with it.")
    return 0
