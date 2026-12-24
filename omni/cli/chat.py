"""`omni chat --ckpt DIR`: talk to a trained checkpoint in the terminal (Chapter 05).

Text only for now; Chapters 14 and 17 add `--audio`, `--image` and `--speak`. The checkpoint folder
must hold `model.safetensors`, `config.resolved.toml` and `tokenizer.json`, as the pretrain stage
writes them.
"""

import sys
from pathlib import Path

from omni.core.config import load_config
from omni.core.errors import ConfigError


def add_arguments(parser) -> None:
    """Register `omni chat` arguments."""
    parser.add_argument("--ckpt", required=True, help="a checkpoint folder")
    parser.add_argument("--prompt", help="answer one prompt and exit (default: interactive)")
    parser.add_argument("--max-tokens", type=int, default=200, help="new tokens per answer")
    parser.add_argument("--temperature", type=float, default=0.8, help="0 means greedy")
    parser.add_argument("--top-k", type=int, default=None, help="keep only the k best tokens")
    parser.add_argument("--top-p", type=float, default=0.95, help="nucleus sampling threshold")
    parser.add_argument("--seed", type=int, default=None, help="make sampling repeatable")


def load_model(ckpt: Path):
    """Load (model, tokenizer) from a checkpoint folder."""
    from omni.core.checkpoint import load_checkpoint
    from omni.nn.gpt import GPT, GPTConfig
    from omni.tokenizers.bpe import BPETokenizer

    for name in ("model.safetensors", "config.resolved.toml", "tokenizer.json"):
        if not (ckpt / name).exists():
            raise ConfigError(f"{ckpt} has no {name}; is it a checkpoint folder?")
    cfg = load_config(ckpt / "config.resolved.toml")
    model = GPT(GPTConfig.from_config(cfg))
    load_checkpoint(ckpt, model, restore_rng=False)
    return model.eval(), BPETokenizer.load(ckpt / "tokenizer.json")


def answer(model, tok, prompt: str, args) -> str:
    """Stream a continuation of `prompt` to stdout; return the full text."""
    import torch

    from omni.nn.sampling import stream

    eos = tok.special["<|eos|>"]
    ids = torch.tensor([tok.encode(prompt) or [eos]])
    new, shown = [], ""
    for token in stream(model, ids, args.max_tokens, args.temperature, args.top_k, args.top_p):
        if token == eos:
            break
        new.append(token)
        text = tok.decode(new).rstrip("\ufffd")  # hold back half of a multi-byte character
        print(text[len(shown) :], end="", flush=True)
        shown = text
    print(flush=True)
    return tok.decode(new)


def run(args) -> int:
    """Answer one prompt, or chat until an empty line or end of input."""
    import torch

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tok = load_model(Path(args.ckpt))
    if args.prompt is not None:
        print(args.prompt, end="", flush=True)
        answer(model, tok, args.prompt, args)
        return 0
    print("Type a prompt and press Enter. An empty line quits.", file=sys.stderr)
    while True:
        try:
            prompt = input("> ")
        except EOFError:
            break
        if not prompt.strip():
            break
        answer(model, tok, prompt, args)
    return 0
