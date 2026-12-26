"""GENERATED from chapters/ch10_distributed/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train a config's stage on N simulated CPU ranks; print each rank's final loss."""
    import argparse

    from omni.train.distributed.launch import run_rank, simulate

    parser = argparse.ArgumentParser(description="Chapter 10: distributed training")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--world-size", type=int, default=2, help="simulated processes")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    losses = simulate(run_rank, args.world_size, args.config, args.overrides, timeout=3600)
    print(f"final loss by rank: {[round(x, 3) for x in losses]}")


if __name__ == "__main__":
    main()
