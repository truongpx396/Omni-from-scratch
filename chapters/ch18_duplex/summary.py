"""GENERATED from chapters/ch18_duplex/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train a full-duplex model from a config; report replies, stops and answer timing."""
    import argparse

    import numpy as np

    from omni.audio.duplex import duplex_scores, train_duplex
    from omni.audio.talker import load_codec
    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE

    parser = argparse.ArgumentParser(description="Chapter 18: full duplex")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, data, result = train_duplex(cfg, load_codec(cfg.talker.codec, cfg),
                                       resume=resolve_resume(args.resume, cfg), device=args.device)
    scores = duplex_scores(model, data, range(10**7, 10**7 + 20))
    stops = [s for s in scores["stop frames"] if s is not None] or [float("nan")]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f}; replies right "
          f"{scores['replies right']:.0%}; median stop after a cut {80 * np.median(stops):.0f} ms")


if __name__ == "__main__":
    main()
