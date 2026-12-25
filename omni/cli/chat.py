"""`omni chat --ckpt DIR [--image PATH | --audio PATH]`: talk to a checkpoint in the terminal.

The checkpoint folder must hold `model.safetensors`, `config.resolved.toml` and `tokenizer.json`,
as every training stage writes them. The config says what the model is:

- a text model (Chapter 05's or Chapter 06's): continue the prompt;
- a vision-language model (`vision.encoder` set, Chapter 13): `--image PATH` (PNG, or any format
  with Pillow) and a question; without a prompt it asks for a caption;
- a speech-in model (`audio.encoder` set, Chapter 14): `--audio PATH` (16 kHz WAV) and an
  instruction; without a prompt it asks for a transcript.

- a Thinker–Talker model (`talker.codec` set, Chapter 17): with `--speak`, the Thinker writes the
  answer and the Talker speaks it. Each spoken answer is saved as a WAV file (and played when
  `sounddevice` is installed), and `first_audio_ms` is printed per turn.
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
    parser.add_argument("--speak", action="store_true", help="speak answers (Thinker-Talker)")
    parser.add_argument("--out-dir", default="runs/chat", help="where spoken answers are saved")


def model_kind(cfg) -> str:
    """'speech-out', 'video', 'image', 'audio' or 'text', from the config's sections."""
    if cfg.talker.codec:
        return "speech-out"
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
    if kind == "speech-out":
        model, codec = load_thinker_talker(cfg, tok)
        load_checkpoint(ckpt, model, restore_rng=False)
        model.codec = codec  # attached after loading: the codec's weights live in its own folder
        return model.eval(), tok, cfg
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


def load_thinker_talker(cfg, tok):
    """(an empty ThinkerTalker shaped like the checkpoint's config, its codec) (Chapter 17)."""
    from omni.audio.talker import Talker, ThinkerTalker, codebook_size, load_codec
    from omni.nn.modern.model import ModernConfig, ModernGPT

    codec = load_codec(cfg.talker.codec, cfg)
    cfg.model.vocab_size = tok.vocab_size
    t = cfg.talker
    talker = Talker(
        cfg.model.d_model, t.n_codebooks, codebook_size(codec), t.d_model, t.n_layers, t.n_heads
    )
    model = ThinkerTalker(
        ModernGPT(ModernConfig.from_config(cfg)), talker, tok.special["<|pad|>"], t.cond_len
    )
    return model, codec


def speak_answer(model, tok, text: str, out: Path) -> dict:
    """Stream the Talker's speech for text into a WAV file; play it if possible; return timings."""
    import numpy as np

    from omni.audio.latency import LatencyMeter
    from omni.audio.streaming import stream_audio
    from omni.data.multimodal.synth_speech import write_wav

    report = LatencyMeter().measure(stream_audio(model, model.codec, tok.encode(text) or [0]))
    audio = np.concatenate([c.numpy() for c in report["chunks"]] or [np.zeros(1)])
    out.parent.mkdir(parents=True, exist_ok=True)
    write_wav(out, audio, model.codec.sample_rate)
    try:
        import sounddevice

        sounddevice.play(audio, model.codec.sample_rate, blocking=True)
    except Exception:  # no sound library or no speakers: the WAV file is enough
        pass
    print(f"[first_audio_ms={report['first_audio_ms']:.0f}] spoken answer saved to {out}")
    return report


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


CHAT_STAGES = {"sft", "lora", "dpo", "grpo"}  # fine-tuned with Chapter 11's chat template


def answer(model, tok, prompt: str, args, chat: bool = False) -> str:
    """Stream a continuation of `prompt` (or, with chat, a reply to it) to stdout; return it."""
    import torch

    from omni.nn.sampling import stream

    if chat:
        from omni.train.chat_template import encode_chat

        user = [{"role": "user", "content": prompt}]
        ids, stop = encode_chat(tok, user, add_generation_prompt=True)[0], "<|im_end|>"
    else:
        ids, stop = tok.encode(prompt) or [tok.special["<|eos|>"]], "<|eos|>"
    new, shown, stop_id = [], "", tok.special[stop]
    for token in stream(
        model, torch.tensor([ids]), args.max_tokens, args.temperature, args.top_k, args.top_p
    ):
        if token == stop_id:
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
    if args.speak != (model_kind(cfg) == "speech-out"):
        raise ConfigError(
            "--speak needs a Thinker-Talker checkpoint (Chapter 17), and such a "
            "checkpoint needs --speak"
        )
    if args.speak:
        return speak_loop(model, tok, args)
    media = load_media(args, cfg)
    if media:  # describe or transcribe first (or answer --prompt), then take questions
        answer_media(model, tok, media, args.prompt, args)
        if args.prompt is not None:
            return 0
    chat = cfg.train.stage in CHAT_STAGES
    if args.prompt is not None:
        if not chat:  # a base model continues the prompt, so show it first
            print(args.prompt, end="", flush=True)
        answer(model, tok, args.prompt, args, chat)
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
            answer(model, tok, prompt, args, chat)
    return 0


def speak_loop(model, tok, args) -> int:
    """Answer with the Thinker, then speak the answer with the Talker; one turn or a session."""
    prompts = [args.prompt] if args.prompt is not None else None
    turn = 0
    while True:
        if prompts is not None:
            if not prompts:
                return 0
            prompt = prompts.pop()
        else:
            try:
                prompt = input("> ")
            except EOFError:
                return 0
            if not prompt.strip():
                return 0
        print(prompt, end="", flush=True)
        text = answer(model.thinker, tok, prompt, args)
        turn += 1
        speak_answer(model, tok, text.strip() or prompt, Path(args.out_dir) / f"answer_{turn}.wav")
