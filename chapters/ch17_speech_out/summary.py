"""GENERATED from chapters/ch17_speech_out/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train a Talker from a config; report held-out accuracy and time to first audio."""
    import argparse
    import random

    from omni.audio.latency import LatencyMeter
    from omni.audio.streaming import stream_audio
    from omni.audio.talker import speech_accuracy, train_talker
    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.data.multimodal.synth_speech import instruction_pair

    parser = argparse.ArgumentParser(description="Chapter 17: speaking")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, tok, codec, data, result = train_talker(cfg, resume=resolve_resume(args.resume, cfg),
                                                  device=args.device)
    texts = [instruction_pair(random.Random(10**7 + i))[1] for i in range(20)]
    exact, codes_right = speech_accuracy(model, tok, data, texts)
    latency = LatencyMeter().measure(stream_audio(model, codec, tok.encode(texts[0])))
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f}; held-out answers "
          f"frame-exact {exact:.0%}, codes right {codes_right:.1%}; "
          f"first audio {latency['first_audio_ms']:.0f} ms")


if __name__ == "__main__":
    main()
