"""GENERATED from chapters/ch20_omni/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Stage S3 from a config; print the steps per modality and the held-out scores."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.omni_model.balance import omni_scores, train_omni

    parser = argparse.ArgumentParser(description="Chapter 20: the omni Thinker")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    thinker, tok, data, _ = train_omni(cfg, resume=resolve_resume(args.resume, cfg))
    scores = omni_scores(thinker, tok, cfg, n=30)
    print(f"steps per modality {data.sampler.count}; "
          f"scores {({k: round(v, 2) for k, v in scores.items()})}")


if __name__ == "__main__":
    main()
