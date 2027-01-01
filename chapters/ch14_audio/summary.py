"""GENERATED from chapters/ch14_audio/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train speech recognition from a config and report the held-out word error rate."""
    import argparse

    from omni.audio.asr import evaluate_wer, train_asr
    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE

    parser = argparse.ArgumentParser(description="Chapter 14: hearing speech")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, data, result = train_asr(cfg, resume=resolve_resume(args.resume, cfg),
                                   device=args.device)
    error, _ = evaluate_wer(model, data.val)
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f}, "
          f"held-out word error rate {error:.1%}")


if __name__ == "__main__":
    main()
