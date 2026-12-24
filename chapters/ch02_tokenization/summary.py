"""GENERATED from chapters/ch02_tokenization/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train a BPE tokenizer from a config file, save it, and report compression."""
    import argparse

    from omni.core.config import load_config
    from omni.core.logging import make_run_dir
    from omni.tokenizers.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Chapter 02: text data and tokenization")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    raw = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes]
    text = raw.decode("utf-8", errors="ignore")
    tok = BPETokenizer.train(text, vocab_size=cfg.model.vocab_size)
    out = make_run_dir(cfg) / "tokenizer.json"
    tok.save(out)
    held_out = text[-50_000:]
    ok = tok.decode(tok.encode(held_out)) == held_out
    ratio = len(held_out.encode("utf-8")) / len(tok.encode(held_out))
    print(f"trained {len(tok.merges)} merges on {len(raw):,} bytes -> {out}")
    print(f"round trip: {ok}   bytes per token: {ratio:.2f}")


if __name__ == "__main__":
    main()
