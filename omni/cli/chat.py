"""`omni chat --ckpt DIR [--image PATH | --audio PATH]`: talk to a checkpoint in the terminal.

The checkpoint folder must hold `model.safetensors`, `config.resolved.toml` and `tokenizer.json`,
as every training stage writes them. The config says what the model is:

- a text model (Chapter 05's or Chapter 06's): continue the prompt;
- a vision-language model (`vision.encoder` set, Chapter 13): `--image PATH` (PNG, or any format
  with Pillow) and a question; without a prompt it asks for a caption;
- a speech-in model (`audio.encoder` set, Chapter 14): `--audio PATH` (16 kHz WAV) and an
  instruction; without a prompt it asks for a transcript.

Chapter 17 adds `--speak`.
"""

import sys
from pathlib import Path

from omni.core.config import load_config
from omni.core.errors import ConfigError


def add_arguments(parser) -> None:
    """Register `omni chat` arguments."""
    parser.add_argument("--ckpt", required=True, help="a checkpoint folder, or artifact:<id>")
    parser.add_argument("--prompt", help="answer one prompt and exit (default: interactive)")
    parser.add_argument("--max-tokens", type=int, default=200, help="new tokens per answer")
    parser.add_argument("--temperature", type=float, default=0.8, help="0 means greedy")
    parser.add_argument("--top-k", type=int, default=None, help="keep only the k best tokens")
    parser.add_argument("--top-p", type=float, default=0.95, help="nucleus sampling threshold")
    parser.add_argument("--seed", type=int, default=None, help="make sampling repeatable")
    parser.add_argument("--image", help="an image to ask about (vision-language checkpoints)")
    parser.add_argument("--audio", help="a 16 kHz WAV recording (speech-in checkpoints)")


def model_kind(cfg) -> str:
    """'video', 'image', 'audio' or 'text', from which encoders the config names."""
    if cfg.vision.encoder and cfg.audio.encoder:
        return "video"
    return "image" if cfg.vision.encoder else "audio" if cfg.audio.encoder else "text"


def load_model(ckpt: Path):
    """Load (model, tokenizer, config) from a checkpoint folder."""
    from omni.core.checkpoint import load_checkpoint
    from omni.tokenizers.bpe import BPETokenizer

    for name in ("model.safetensors", "config.resolved.toml", "tokenizer.json"):
        if not (ckpt / name).exists():
            raise ConfigError(f"{ckpt} has no {name}; is it a checkpoint folder?")
    cfg = load_config(ckpt / "config.resolved.toml")
    tok = BPETokenizer.load(ckpt / "tokenizer.json")
    kind = model_kind(cfg)
    if kind == "video":
        raise ConfigError("audio-visual checkpoints are scored with Chapter 15's tools, not chat")
    if kind == "image":
        from omni.vision.vlm import build_vlm

        model = build_vlm(cfg, tok, pretrained=False)
    elif kind == "audio":
        from omni.audio.speech_lm import build_speech_lm

        model = build_speech_lm(cfg, tok, pretrained=False)
    else:
        from omni.bench.harness import build_model  # Chapter 05's or Chapter 06's model

        cfg.model.vocab_size = tok.vocab_size
        model = build_model(cfg)
    load_checkpoint(ckpt, model, restore_rng=False)
    return model.eval(), tok, cfg


def load_media(args, cfg):
    """{"image": tensor} or {"audio": tensor} from --image / --audio, checked against the model."""
    kind = model_kind(cfg)
    if (args.image and kind != "image") or (args.audio and kind != "audio"):
        raise ConfigError(f"this checkpoint is a {kind} model; it cannot read that file")
    if kind == "image":
        if not args.image:
            raise ConfigError("this vision-language checkpoint needs --image PATH")
        from omni.data.multimodal.collate import to_images
        from omni.data.multimodal.image_text import read_png

        return {"image": to_images([read_png(args.image)], cfg.vision.image_size)}
    if kind == "audio":
        if not args.audio:
            raise ConfigError("this speech-in checkpoint needs --audio PATH (16 kHz WAV)")
        from omni.audio.mel import read_wav
        from omni.data.multimodal.audio_text import batch_features

        samples, rate = read_wav(args.audio)
        if rate != cfg.audio.sample_rate:
            raise ConfigError(f"{args.audio} is {rate} Hz; resample it to {cfg.audio.sample_rate}")
        return {"audio": batch_features([samples], cfg.audio.window_seconds)[0]}
    return {}


def answer_media(model, tok, media, prompt, args) -> str:
    """Print and return the model's answer about an image or a recording."""
    from omni.vision.vlm import answer

    name = next(iter(media))
    default = "caption:" if name == "image" else "transcribe:"
    text = answer(model, tok, media, f"<|{name}|>{prompt or default}", args.max_tokens)
    print(text, flush=True)
    return text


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
    ckpt = Path(args.ckpt)
    if args.ckpt.startswith("artifact:"):  # downloaded and verified, like omni fetch
        from omni.core.artifacts import fetch

        ckpt = fetch(args.ckpt.removeprefix("artifact:"))
    model, tok, cfg = load_model(ckpt)
    media = load_media(args, cfg)
    if media:  # describe or transcribe first (or answer --prompt), then take questions
        answer_media(model, tok, media, args.prompt, args)
        if args.prompt is not None:
            return 0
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
        if media:
            answer_media(model, tok, media, prompt, args)
        else:
            answer(model, tok, prompt, args)
    return 0
