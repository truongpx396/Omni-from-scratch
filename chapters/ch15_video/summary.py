"""GENERATED from chapters/ch15_video/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train an audio-visual model from a config and report accuracy per kind of question."""
    import argparse

    from omni.core.config import load_config
    from omni.data.multimodal.video_text import load_clips
    from omni.video.avlm import av_accuracy, train_av

    parser = argparse.ArgumentParser(description="Chapter 15: time and sync")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, tok, data, result = train_av(cfg, device=args.device)
    clips = load_clips(cfg.resolve("data/samples/video/annotations.jsonl")) + data.val[:27]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f}")
    for question, score in av_accuracy(model, tok, clips, cfg).items():
        print(f"{score:5.0%}  {question}")


if __name__ == "__main__":
    main()
