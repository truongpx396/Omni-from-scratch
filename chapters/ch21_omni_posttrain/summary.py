"""GENERATED from chapters/ch21_omni_posttrain/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Stage S4 from a config; print every kind's held-out score and the text guard."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.omni_model.posttrain import omni_chat_scores, train_omni_sft

    parser = argparse.ArgumentParser(description="Chapter 21: omni post-training")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    thinker, tok, _ = train_omni_sft(cfg, resume=resolve_resume(args.resume, cfg))
    scores = omni_chat_scores(thinker, tok, cfg, n=30)
    print({k: f"{v:.0%}" for k, v in scores.items()})


if __name__ == "__main__":
    main()
