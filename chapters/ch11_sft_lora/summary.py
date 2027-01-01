"""GENERATED from chapters/ch11_sft_lora/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Fine-tune a base model from a config; report the instruction-following score."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.train.sft import load_base, task_score, train_sft

    parser = argparse.ArgumentParser(description="Chapter 11: instruction tuning")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    base, tok = load_base(cfg, args.device)
    before = task_score(base, tok, "ifeval-mini")[0]
    model, tok, _, result = train_sft(cfg, resume=resolve_resume(args.resume, cfg),
                                     device=args.device)
    after = task_score(model, tok, "ifeval-mini")[0]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f}; "
          f"instruction-following score: base {before:.0%} -> fine-tuned {after:.0%}")


if __name__ == "__main__":
    main()
