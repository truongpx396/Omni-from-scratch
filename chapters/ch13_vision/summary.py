"""GENERATED from chapters/ch13_vision/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train a vision-language model from a config and report held-out question accuracy."""
    import argparse
    from pathlib import Path

    from omni.core.config import load_config
    from omni.data.multimodal.image_text import load_records
    from omni.vision.vlm import train_vlm, vqa_accuracy

    parser = argparse.ArgumentParser(description="Chapter 13: images as tokens")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, tok, result = train_vlm(cfg, "both", device=args.device)
    samples = Path(cfg.resolve("data/samples/images/annotations.jsonl"))
    accuracy = vqa_accuracy(model, tok, load_records(samples), cfg.vision.image_size)
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f}, "
          f"held-out question accuracy {accuracy:.0%}")


if __name__ == "__main__":
    main()
