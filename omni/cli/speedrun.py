"""`omni speedrun --tier {smoke,baseline,pro} [--from-scratch] [--addons ...]` (Chapter 24).

Runs the whole omni pipeline (stages S0 to S6) from `speedrun/configs/<tier>.toml`, resuming
finished stages, and writes `runs/<run-id>/report.json`.
"""

from pathlib import Path

from omni.core.errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]
ADDONS = ("duplex", "imagegen", "second_language")


def add_arguments(parser) -> None:
    """Options of `omni speedrun`."""
    parser.add_argument("--tier", choices=["smoke", "baseline", "pro"], default="smoke")
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="no reused components (speedrun/configs/all_from_scratch.toml)",
    )
    parser.add_argument("--addons", default="", help="comma-separated: duplex, imagegen")
    parser.add_argument("--config", default=None, help="a speedrun config (overrides --tier)")
    parser.add_argument("--run-id", default=None, help="the run folder name under runs/")
    parser.add_argument("--out", default="runs", help="where runs go")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every stage's steps")
    parser.add_argument("--start-from", default=None, help="begin at a later stage, e.g. S3")
    parser.add_argument("--init", default=None, help="checkpoint of the stage before --start-from")


def config_for(args) -> Path:
    """The speedrun config file the options name."""
    if args.config:
        return Path(args.config)
    if args.from_scratch and args.tier != "smoke":  # the smoke tier reuses nothing already
        return ROOT / "speedrun" / "configs" / "all_from_scratch.toml"
    return ROOT / "speedrun" / "configs" / f"{args.tier}.toml"


def run(args) -> int:
    """Run the speedrun and print where the report card is."""
    from omni.speedrun.orchestrate import run_speedrun

    addons = [a for a in args.addons.split(",") if a]
    unknown = sorted(set(addons) - set(ADDONS))
    if unknown:
        raise ConfigError(f"unknown add-on(s) {unknown}; choose from {', '.join(ADDONS)}")
    if "second_language" in addons:
        raise ConfigError(
            "the second-language add-on is a recipe: "
            "chapters/ch24_capstone/bonus/01_add_your_own_language"
        )
    if args.start_from and not args.init:
        raise ConfigError("--start-from needs --init: the checkpoint of the stage before it")
    run_id = args.run_id or f"speedrun-{args.tier}{'-scratch' if args.from_scratch else ''}"
    report = run_speedrun(
        config_for(args),
        args.out,
        run_id,
        addons,
        args.scale,
        args.start_from,
        args.init,
        args.from_scratch,
    )
    print(
        f"report card: {Path(args.out) / run_id / 'report.json'} "
        f"({report['wall_clock_hours']:.2f} h, US${report['cost_usd']})"
    )
    return 0
