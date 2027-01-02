"""GENERATED from chapters/ch19_imagegen/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train the flow design from a config; report faithfulness on 64 held-out captions."""
    import argparse

    import numpy as np
    import torch

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.data.multimodal.image_text import make_scene
    from omni.imagegen.faithfulness import faithfulness
    from omni.imagegen.flow_head import train_imagegen
    from omni.imagegen.sampler import generate_images

    parser = argparse.ArgumentParser(description="Chapter 19: generating images")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, tok, _ = train_imagegen(cfg, resume=resolve_resume(args.resume, cfg))
    tests = [make_scene(10**7 + 5000 + i) for i in range(64)]
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(s["caption"])) for s in tests],
                                          batch_first=True, padding_value=tok.special["<|pad|>"])
    model.eval()
    scores = []
    for scale in (1.0, cfg.imagegen.cfg_scale):
        images = generate_images(model, ids, cfg.imagegen.sampling_steps, scale,
                                 torch.Generator().manual_seed(0))
        scores.append(np.mean([faithfulness(im, s["caption"])
                               for im, s in zip(images, tests, strict=True)]))
    print(f"faithfulness: guidance 1.0 {scores[0]:.0%}, guidance {cfg.imagegen.cfg_scale:g} "
          f"{scores[1]:.0%} (a blank image: about 50%)")


if __name__ == "__main__":
    main()
