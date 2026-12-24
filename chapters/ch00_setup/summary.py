"""GENERATED from chapters/ch00_setup/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Check the machine with `omni doctor`; print the recommended track."""
    import argparse

    from omni.cli.main import main as omni
    from omni.core.config import load_config

    parser = argparse.ArgumentParser(description="Chapter 00: setup")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    load_config(args.config, args.overrides)  # proves the config system works
    return omni(["doctor"])


if __name__ == "__main__":
    main()
