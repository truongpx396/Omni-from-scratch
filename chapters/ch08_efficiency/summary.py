"""GENERATED from chapters/ch08_efficiency/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Run the efficiency ladder for a config and print the results table."""
    import argparse

    from omni.bench.harness import format_table, run_ladder

    parser = argparse.ArgumentParser(description="Chapter 08: efficiency on one GPU")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    print(format_table(run_ladder(args.config, args.overrides, device=args.device)))


if __name__ == "__main__":
    main()
