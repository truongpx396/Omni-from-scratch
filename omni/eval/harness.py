# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

import importlib
import inspect
import time
from dataclasses import dataclass
from pathlib import Path

from omni.cli.chat import CHAT_STAGES, load_model, model_kind
from omni.core.checkpoint import load_checkpoint
from omni.core.config import load_config
from omni.core.device import DEVICE
from omni.tokenizers.bpe import BPETokenizer

TASKS = ["core-mini", "ifeval-mini", "gsm8k-mini", "humaneval-mini", "vqa-mini",
         "wer-librispeech-mini", "tts-intelligibility", "avqa-mini"]


@dataclass
class Bundle:
    """A loaded checkpoint: kind is text, chat, image, audio, asr, video or speech-out."""

    kind: str
    model: object
    tok: object
    cfg: object
    path: Path


def load_bundle(ckpt, device=DEVICE):
    """Load any checkpoint folder from earlier chapters, and work out its kind."""
    ckpt = Path(ckpt)
    cfg = load_config(ckpt / "config.resolved.toml")
    if not (ckpt / "tokenizer.json").exists():  # Chapter 14's speech recognizer
        from omni.audio.asr import CTCModel
        from omni.audio.encoder import AudioEncoder
        a = cfg.audio
        model = CTCModel(AudioEncoder(a.n_mels, a.width, a.layers, a.heads, downsample=4))
        load_checkpoint(ckpt, model, restore_rng=False)
        return Bundle("asr", model.to(device).eval(), None, cfg, ckpt)
    if model_kind(cfg) == "video":  # Chapter 15's audio-video model
        from omni.video.avlm import build_av_model
        tok = BPETokenizer.load(ckpt / "tokenizer.json")
        model = build_av_model(cfg, tok)
        load_checkpoint(ckpt, model, restore_rng=False)
        return Bundle("video", model.to(device).eval(), tok, cfg, ckpt)
    if (ckpt / "quant.json").exists():  # written by `omni quantize`; Chapter 23 loads it
        return importlib.import_module("omni.infer.quant").load_quantized(ckpt, cfg, device)
    model, tok, cfg = load_model(ckpt)
    kind = model_kind(cfg)
    kind = "chat" if kind == "text" and cfg.train.stage in CHAT_STAGES else kind
    return Bundle(kind, model.to(device).eval(), tok, cfg, ckpt)


def task_module(name):
    """The module of a task name, such as 'core-mini' -> omni/eval/tasks/core_mini.py."""
    return importlib.import_module(f"omni.eval.tasks.{name.replace('-', '_')}")


def run_task(bundle, name, n=None, **options):
    """{"group", "scores", "n", "seconds"} for one task, or {"skipped": reason}."""
    module = task_module(name) if isinstance(name, str) else name  # a name, or a module itself
    kinds, group = getattr(module, "MODEL_KINDS", {"chat"}), getattr(module, "GROUP", "text")
    if bundle.kind not in kinds:
        return {"skipped": f"needs a {' or '.join(sorted(kinds))} model, not {bundle.kind}"}
    start = time.perf_counter()
    if hasattr(module, "run"):
        accepted = inspect.signature(module.run).parameters  # pass each task only its options
        try:
            scores = module.run(bundle, n, **{k: v for k, v in options.items() if k in accepted})
        except LookupError as missing:  # something the task needs is not there
            return {"skipped": str(missing)}
    else:  # a chat task from Chapters 11 and 12
        scores = {name.replace("-", "_"): chat_task_score(bundle, module, n, **options)}
    return {"group": group, "scores": scores, "n": n, "seconds": time.perf_counter() - start}


def chat_task_score(bundle, module, n=None, path=None, max_new_tokens=24, **_):
    """Mean score of the model's replies to a chat task's items (from path, if it reads files)."""
    from omni.train.sft import reply
    reads_files = "path" in inspect.signature(module.eval_items).parameters
    items = module.eval_items(n or 60, **({"path": path} if path and reads_files else {}))
    return sum(module.score(reply(bundle.model, bundle.tok, [{"role": "user", "content":
               item["prompt"]}], max_new_tokens), item) for item in items) / len(items)


def run_tasks(bundle, names=None, n=None, **options):
    """Run every named task (default: all) on a bundle; returns {task: result}."""
    return {getattr(name, "NAME", name): run_task(bundle, name, n, **options)
            for name in names or TASKS}
