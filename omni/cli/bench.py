"""`omni bench <technique|all> --config FILE [--steps N] [--device D]`: measure speed-ups.

`all` climbs the whole efficiency ladder from Chapter 08: each rung adds one technique on top of
the ones before. A single technique compares it against the baseline. Every row reports tokens
per second, the speed-up over the first row, and the validation loss after the same steps.

Each finished row is saved to `runs/<run.name>/bench-<technique>.jsonl`. Run the same command
again after a stop and it skips rows already measured with the same settings; `--fresh` starts
over.
"""

from omni.core.errors import ConfigError

TECHNIQUES = ["all", "fused-attention", "bf16", "fused-adamw", "compile", "muon"]


def add_arguments(parser) -> None:
    """Register `omni bench` arguments."""
    parser.add_argument("technique", choices=TECHNIQUES, help="one technique, or all of them")
    parser.add_argument("--config", required=True, help="a TOML config (model, data, train)")
    parser.add_argument("--steps", type=int, help="training steps per row (train.max_steps)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--fresh", action="store_true", help="ignore rows saved by earlier runs")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")


def ladder_for(technique: str) -> list:
    """The rows to run: the whole ladder, or the baseline plus one technique."""
    from omni.bench.harness import LADDER

    if technique == "all":
        return LADDER
    name, rung = LADDER[TECHNIQUES.index(technique)]
    baseline = LADDER[0][1] if technique == "fused-attention" else []
    return [("baseline", baseline), (name, rung)]


def run(args) -> int:
    """Run the benchmark and print a Markdown table."""
    from pathlib import Path

    from omni.bench.harness import format_table, run_ladder
    from omni.core.config import load_config
    from omni.core.device import resolve_device

    try:
        device = resolve_device(args.device)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    overrides = list(args.overrides)
    if args.steps:
        overrides.append(f"train.max_steps={args.steps}")
    cfg = load_config(args.config, overrides)
    results = Path(cfg.run.out_dir) / (cfg.run.name or "bench") / f"bench-{args.technique}.jsonl"
    if args.fresh:
        results.unlink(missing_ok=True)
    rows = run_ladder(
        args.config,
        overrides,
        device=str(device),
        ladder=ladder_for(args.technique),
        results=results,
    )
    print(format_table(rows))
    return 0
