"""GENERATED from chapters/ch05_pretraining/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Run the pretrain stage from a config file; report how much the loss dropped."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.train.stages import pretrain

    parser = argparse.ArgumentParser(description="Chapter 05: pretraining a tiny language model")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    result = pretrain.run(cfg, resume=resolve_resume(args.resume, cfg))
    drop = 1 - result["final_loss"] / result["first_loss"]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f} "
          f"(dropped {drop:.0%}), validation {result['val_loss']:.2f}")


if __name__ == "__main__":
    main()
