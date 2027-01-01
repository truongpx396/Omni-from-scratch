"""GENERATED from chapters/ch06_modern_arch/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train the modern model from a config file; report how much the loss dropped."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.train.stages import pretrain_modern

    parser = argparse.ArgumentParser(description="Chapter 06: modern architecture")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    result = pretrain_modern.run(cfg, resume=resolve_resume(args.resume, cfg))
    drop = 1 - result["final_loss"] / result["first_loss"]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f} "
          f"(dropped {drop:.0%}), validation {result['val_loss']:.2f}")


if __name__ == "__main__":
    main()
