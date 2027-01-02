"""GENERATED from chapters/ch16_tokenizers_vq_codec/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train a speech codec from a config and report spectral loss per number of codebooks."""
    import argparse

    import torch

    from omni.audio.losses import multi_scale_stft_loss
    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.tokenizers.codec_scratch import train_codec

    parser = argparse.ArgumentParser(description="Chapter 16: discrete tokenizers")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    codec, crops, result = train_codec(cfg, resume=resolve_resume(args.resume, cfg),
                                       device=args.device)
    clips, _ = crops.get_batch("val", 16, device=args.device)
    codec.eval()
    with torch.no_grad():
        silence = multi_scale_stft_loss(torch.zeros_like(clips), clips).item()
        scores = [multi_scale_stft_loss(codec(clips, n_codebooks=k)[0], clips).item()
                  for k in range(1, cfg.codec.n_codebooks + 1)]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f}; spectral loss: "
          f"silence {silence:.2f}, codec {scores[-1]:.2f} "
          f"(1 codebook {scores[0]:.2f}, all {cfg.codec.n_codebooks} {scores[-1]:.2f})")


if __name__ == "__main__":
    main()
