"""GENERATED from chapters/ch08_efficiency/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Run the efficiency ladder for a config and print the results table."""
    import argparse
    from pathlib import Path

    from omni.bench.harness import format_table, run_ladder
    from omni.core.config import load_config
    from omni.core.device import DEVICE

    parser = argparse.ArgumentParser(description="Chapter 08: efficiency on one GPU")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("--fresh", action="store_true", help="ignore rungs saved by earlier runs")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    results = Path(cfg.run.out_dir) / (cfg.run.name or "bench") / "ladder.jsonl"
    if args.fresh:
        results.unlink(missing_ok=True)
    rows = run_ladder(args.config, args.overrides, device=args.device, results=results)
    print(format_table(rows))


if __name__ == "__main__":
    main()
