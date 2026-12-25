"""`omni eval --ckpt PATH [--config FILE] [--tasks a,b] [--n N] [--out DIR]` (Chapter 22).

Loads any checkpoint, runs every evaluation task that fits its kind (or the named ones), and writes
`eval.json` and `report.md`. A config's `eval.tasks` picks the tasks and its `data.path` points
file-based tasks at real test data.
"""

from pathlib import Path

from omni.core.config import load_config
from omni.core.errors import ConfigError


def add_arguments(parser) -> None:
    """Options of `omni eval`."""
    parser.add_argument("--ckpt", required=True, help="a checkpoint folder, or artifact:<id>")
    parser.add_argument("--config", default=None, help="a TOML config with eval.tasks / data.path")
    parser.add_argument("--tasks", default=None, help="comma-separated task names (default: all)")
    parser.add_argument("--n", type=int, default=None, help="items per task (default: each task's)")
    parser.add_argument("--out", default=None, help="folder for the reports (default: <run>/eval)")
    parser.add_argument("--asr", default=None, help="speech recognizer for tts-intelligibility")


def run(args) -> int:
    """Evaluate, print the table, and write the reports."""
    from omni.eval.harness import TASKS, load_bundle, run_tasks
    from omni.eval.report import markdown_table, write_reports

    ckpt = Path(args.ckpt)
    if args.ckpt.startswith("artifact:"):
        from omni.core.artifacts import fetch

        ckpt = fetch(args.ckpt.removeprefix("artifact:"))
    if not (ckpt / "config.resolved.toml").exists():
        raise ConfigError(f"{ckpt} is not a checkpoint folder (no config.resolved.toml)")
    names, options = None, {}
    if args.config:
        cfg = load_config(args.config)
        names = list(cfg.eval.tasks) or None
        if cfg.data.path and not cfg.data.path.startswith(("task:", "synthetic:")):
            options["path"] = str(cfg.resolve(cfg.data.path))
    if args.tasks:
        names = args.tasks.split(",")
    unknown = sorted(set(names or []) - set(TASKS))
    if unknown:
        raise ConfigError(f"unknown task(s) {unknown}; tasks: {', '.join(TASKS)}")
    if args.asr:
        options["asr"] = args.asr
    bundle = load_bundle(ckpt)
    results = run_tasks(bundle, names, args.n, **options)
    out = Path(args.out) if args.out else ckpt.parent.parent / "eval"
    write_reports(results, out)
    print(f"{bundle.kind} model: {ckpt}\n{markdown_table(results)}\nreports: {out}")
    return 0
