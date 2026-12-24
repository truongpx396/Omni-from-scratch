"""GENERATED from chapters/ch04_gpt/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Build a GPT from a config file; print its size and an (untrained) sample."""
    import argparse

    import torch

    from omni.core.config import load_config
    from omni.core.seed import seed_everything
    from omni.nn.gpt import GPT, GPTConfig, flops_per_token, param_count
    from omni.nn.sampling import generate
    from omni.tokenizers.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Chapter 04: a GPT model from scratch")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.run.seed)
    text = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes].decode("utf-8", "ignore")
    tok = BPETokenizer.train(text, vocab_size=cfg.model.vocab_size)
    c = GPTConfig.from_config(cfg)
    model = GPT(c).eval()
    print(f"parameters: {param_count(c):,}   training FLOPs per token: {flops_per_token(c):,}")
    start = torch.tensor([tok.encode("The")])
    out = generate(model, start, max_new_tokens=12, top_k=20)
    print("sample:", tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
