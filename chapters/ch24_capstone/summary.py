"""GENERATED from chapters/ch24_capstone/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Run a speedrun tier (optionally scaled down) and print its report card's scores."""
    import argparse
    from pathlib import Path

    from omni.speedrun.orchestrate import run_speedrun

    parser = argparse.ArgumentParser(description="Chapter 24: the omni speedrun")
    parser.add_argument("--tier", default="smoke", help="smoke, baseline or pro")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every stage's steps")
    parser.add_argument("--out", default=None, help="where runs go (default: runs/)")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path("../..")
    report = run_speedrun(root / "speedrun" / "configs" / f"{args.tier}.toml",
                          args.out or root / "runs", f"ch24-{args.tier}-x{args.scale:g}",
                          scale=args.scale)
    print(f"{report['wall_clock_hours'] * 60:.1f} minutes; scores {report['scores']}")


if __name__ == "__main__":
    main()
