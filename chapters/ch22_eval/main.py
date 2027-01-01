# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 22: Evaluation done right
#
# **In one sentence:** you will build one command that scores any checkpoint on text, code,
# images, speech and video, and writes a report card you can trust.
#
# **Everyday analogy:** a school report card. One subject's grade says little; grades in every
# subject, on tests the student has not seen, with a note of how sure the teacher is, say a lot.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Checkpoint] --> B[Loader: which kind of model?]
#     B --> C[Tasks that fit it]
#     C --> D[Text and code]
#     C --> E[Images]
#     C --> F[Speech in and out]
#     C --> G[Audio and video]
#     D --> H[Report card]
#     E --> H
#     F --> H
#     G --> H
#     I[Latency and memory] --> H
#     J[Contamination check] --> H
#     classDef data fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class D,E,F,G data
#     class A,B,C model
#     class H,I,J out
# ```
#
# Every chapter so far measured its own model in its own way. An **evaluation harness** puts that in one place.
# It loads a checkpoint, works out what kind of model it is, and runs every task that fits. Then it
# merges the scores into the report card that the capstone's speedrun submits (`report.json`).

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | build a task harness, score multiple choice by likelihood, run generated code safely, score images, speech and video, measure latency, check for contamination, and write a report card |
# | **You need** | the models of Chapters 06, 11 and 13 to 17 (the chapter uses whichever you have) |
# | **Reading time** | about 75 minutes |
# | **Compute** | about 3 minutes on a laptop CPU. Full run: about 1 hour on one 24 GB GPU. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We evaluate the checkpoints that earlier chapters saved in `runs/`. Chapter 06's base model and
# Chapter 11's fine-tuned model are made now if they are missing; the others are used only if you
# ran those chapters.

# %%
import os
import random
import time
from pathlib import Path

import torch

from omni.core.checkpoint import find_checkpoint
from omni.core.config import load_config
from omni.train.stages import pretrain_modern, sft

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
RUNS = Path("../../runs")


def make(stage, config, overrides):
    """Run a stage and return its checkpoint; a quick run saves apart from the real one."""
    cfg = load_config(config, ["run.out_dir=../../runs", *overrides])
    if SMOKE:  # e.g. ch11-quick instead of ch11-sft-smoke
        cfg.train.max_steps = cfg.eval.every_steps = 20
        cfg.run.name = cfg.run.name.split("-")[0] + "-quick"
    stage.run(cfg)
    return RUNS / cfg.run.name / "checkpoints" / "last"


BASE = RUNS / "ch06-smoke/checkpoints/last"
CHAT = RUNS / "ch11-sft-smoke/checkpoints/last"
if not find_checkpoint(BASE):
    BASE = make(pretrain_modern, "../ch06_modern_arch/configs/smoke.toml", [])
if not find_checkpoint(CHAT):
    CHAT = make(sft, "../ch11_sft_lora/configs/smoke.toml", [f"train.init_from={BASE.resolve()}"])
OTHERS = {name: RUNS / name / "checkpoints/last"
          for name in ("ch13-smoke", "ch14-smoke", "ch14-speech-lm", "ch15-smoke", "ch17-smoke")}
OTHERS = {name: path for name, path in OTHERS.items() if find_checkpoint(path)}
print(f"text: {BASE}\nchat: {CHAT}\nothers found: {sorted(OTHERS) or 'none'}")

# %% [markdown]
# ## 1. What to measure
#
# A good evaluation answers one question per number, on data the model never trained on, in a way
# you can repeat. For an omni model that means one or two tasks per ability:
#
# | Ability | Task | Metric | Model kind |
# |---|---|---|---|
# | Knowledge | `core-mini`: multiple choice | accuracy, chance 25% | any language model |
# | Following instructions | `ifeval-mini` (Chapter 11) | share of rules followed | chat |
# | Math | `gsm8k-mini` (Chapter 12) | final-answer accuracy | chat |
# | Code | `humaneval-mini`: write a function | share passing its tests | any language model |
# | Seeing | `vqa-mini`: questions about images, plus captions | accuracy; CIDEr-lite | image |
# | Hearing | `wer-librispeech-mini`: transcription | word error rate, lower is better | speech in, or speech recognition |
# | Speaking | `tts-intelligibility`: transcribe what the model says | WER of its speech | speech out |
# | Audio and video | `avqa-mini`: questions about clips | accuracy | audio-video |
#
# Next to the scores go **latency** (time to the first token and the first audio) and *memory*,
# and a check that the test data did not leak into training.

# %% [markdown]
# ## 2. The harness
#
# A task is a module in `omni/eval/tasks/` with a `run(bundle, n)` function that returns a dict of
# metrics. It also says which model kinds it fits (`MODEL_KINDS`) and which part of the report
# card its numbers go to (`GROUP`). Chapter 11 and 12's chat tasks have no `run`: the harness
# scores them the way Chapter 11's `task_score` does, so they plug in unchanged.
#
# A **bundle** is a loaded checkpoint and everything needed to use it: the model, the tokenizer,
# the config, and its *kind*. `load_bundle` works the kind out from the checkpoint itself, reusing
# `omni chat`'s loader. Two kinds need care: a speech recognizer from Chapter 14 has no tokenizer,
# and audio-video models load with Chapter 15's builder. This becomes `omni/eval/harness.py`.

# %% tags=["export=omni/eval/harness.py"]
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

# %% [markdown]
# `load_bundle` handles the two special kinds first, then hands everything else to `omni chat`'s
# loader. A text model whose config names a post-training stage is a chat model.

# %% tags=["export=omni/eval/harness.py"]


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

# %% [markdown]
# `run_task` checks that the task fits the model, runs it, and times it. A task that does not fit
# is reported as skipped, with the reason, never as a zero.

# %% tags=["export=omni/eval/harness.py"]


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

# %% [markdown]
# ## 3. Multiple choice by likelihood
#
# How do you ask a base model a multiple-choice question? Not by letting it write "B": a small model
# writes anything. Instead, compare how likely the model finds each choice after the question, and
# pick the most likely one. This is how the DataComp benchmark suite that nanochat reports, and
# most other pretraining evaluations, work.
#
# Longer choices have more tokens, so their total log-probability is lower. We average over the
# choice's tokens instead. Our `core-mini` has 40 short questions written for this course; chance is
# 25%. This becomes `omni/eval/tasks/core_mini.py`.

# %% tags=["export=omni/eval/tasks/core_mini.py"]
import json

import torch

from omni.core.paths import REPO_ROOT

MODEL_KINDS, GROUP = {"text", "chat"}, "text"
DATA = REPO_ROOT / "data" / "samples" / "text" / "core_mini.jsonl"


@torch.no_grad()
def choice_logprob(model, tok, context, choice):
    """Mean log-probability of the choice's tokens, given the context."""
    device = next(model.parameters()).device
    ctx, ans = tok.encode(context), tok.encode(" " + choice.strip())
    ids = torch.tensor([ctx + ans], device=device)
    logp = torch.log_softmax(model(ids)[0][0, :-1].float(), dim=-1)
    picked = logp[len(ctx) - 1:].gather(-1, ids[0, len(ctx):, None])
    return picked.mean().item()


def load_items(path=DATA):
    """Items {"context", "choices", "answer" (index)} from a .jsonl file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(bundle, n=None, path=None):
    """{"core_mini": accuracy}: the most likely choice must be the right one."""
    items, right = load_items(path or DATA)[:n], 0
    for item in items:
        scores = [choice_logprob(bundle.model, bundle.tok, item["context"], c)
                  for c in item["choices"]]
        right += scores.index(max(scores)) == item["answer"]
    return {"core_mini": right / len(items)}

# %% [markdown]
# Score the base model and the fine-tuned model. Both should be near chance: a 128-wide model
# trained for two minutes knows little. That is a useful result too, because it sets the floor
# that bigger runs must beat.

# %%
from omni.eval.harness import load_bundle, run_task

bundles = {"base": load_bundle(BASE), "chat": load_bundle(CHAT)}
for name, bundle in bundles.items():
    result = run_task(bundle, "core-mini", n=10 if SMOKE else None)
    print(f"{name} ({bundle.kind}): core-mini {result['scores']['core_mini']:.0%}")

# %% [markdown]
# ## 4. Code that runs: execute it, carefully
#
# For code, the honest test is to run it. HumanEval gives a function's signature and docstring; the
# model writes the body; hidden tests decide. Running code a model wrote is risky, so we run each
# attempt in a *separate Python process*, in an empty temporary folder, with Python's isolated
# mode (`-I`) and a time limit. That stops infinite loops and accidental damage to your files, but
# it is not a security boundary. For untrusted models, run evaluations in a container or virtual
# machine with no network.
#
# Our `humaneval-mini` has 8 small problems. Completion is greedy and stops where a new top-level
# block would start. The metric is **pass@1**: the share of problems whose single attempt passes.
# This becomes `omni/eval/tasks/humaneval_mini.py`.

# %% tags=["export=omni/eval/tasks/humaneval_mini.py"]
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

MODEL_KINDS, GROUP = {"text", "chat"}, "text"
PROBLEMS = [
    ("def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n",
     "assert add(2, 3) == 5\nassert add(-1, 1) == 0"),
    ("def is_even(n):\n    \"\"\"Return True if n is even.\"\"\"\n",
     "assert is_even(4)\nassert not is_even(7)"),
    ("def square(x):\n    \"\"\"Return x times x.\"\"\"\n",
     "assert square(3) == 9\nassert square(-2) == 4"),
    ("def first(items):\n    \"\"\"Return the first element of a list.\"\"\"\n",
     "assert first([4, 5]) == 4\nassert first(['a']) == 'a'"),
    ("def count_vowels(text):\n    \"\"\"Return how many of a, e, i, o, u are in text.\"\"\"\n",
     "assert count_vowels('banana') == 3\nassert count_vowels('xyz') == 0"),
    ("def reverse(text):\n    \"\"\"Return text backwards.\"\"\"\n",
     "assert reverse('abc') == 'cba'\nassert reverse('') == ''"),
    ("def largest(numbers):\n    \"\"\"Return the largest number in a list.\"\"\"\n",
     "assert largest([3, 9, 2]) == 9\nassert largest([-5, -1]) == -1"),
    ("def word_count(text):\n    \"\"\"Return the number of words in text.\"\"\"\n",
     "assert word_count('a b c') == 3\nassert word_count('one') == 1"),
]


def passes(code, tests, timeout=5.0):
    """True if code followed by tests runs without error in a fresh, isolated process."""
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "attempt.py"
        script.write_text(code + "\n" + tests + "\n", encoding="utf-8")
        try:
            result = subprocess.run([sys.executable, "-I", str(script)], cwd=folder,
                                    capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0

# %% [markdown]
# Completion reads one token at a time with the key-value cache and cuts the text where the
# function ends: at the first line that is not indented.

# %% tags=["export=omni/eval/tasks/humaneval_mini.py"]


def body_only(text):
    """Keep the indented lines that continue the function; stop at the first top-level line."""
    kept = []
    for line in text.split("\n"):
        if line.strip() and not line.startswith((" ", "\t")):
            break
        kept.append(line)
    return "\n".join(kept)


@torch.no_grad()
def complete(model, tok, prompt, max_new_tokens=48):
    """Greedy continuation of prompt, cut to the function body."""
    device = next(model.parameters()).device
    cache, out = model.new_cache(), []
    logits, _ = model(torch.tensor([tok.encode(prompt)], device=device), cache=cache)
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        if token == tok.special["<|eos|>"]:
            break
        out.append(token)
        logits, _ = model(torch.tensor([[token]], device=device), cache=cache)
    return body_only(tok.decode(out))


def run(bundle, n=None, timeout=5.0):
    """{"humaneval_mini": pass@1} over the problems."""
    problems = PROBLEMS[:n]
    solved = sum(passes(prompt + complete(bundle.model, bundle.tok, prompt), tests, timeout)
                 for prompt, tests in problems)
    return {"humaneval_mini": solved / len(problems)}

# %% [markdown]
# Check the runner itself before trusting it: a right answer passes, a wrong one fails, and an
# endless loop is stopped by the time limit.

# %%
from omni.eval.tasks import humaneval_mini

prompt, tests = humaneval_mini.PROBLEMS[0]
for label, body in [("right", "    return a + b"), ("wrong", "    return a - b"),
                    ("endless loop", "    while True:\n        pass")]:
    start = time.perf_counter()
    ok = humaneval_mini.passes(prompt + body, tests, timeout=2.0)
    print(f"{label:>12}: passes {ok} ({time.perf_counter() - start:.1f} s)")
print("base model pass@1:", run_task(bundles["base"], "humaneval-mini", n=2 if SMOKE else None)
      ["scores"]["humaneval_mini"])

# %% [markdown]
# ## 5. Seeing: answers and captions
#
# Visual question answering (VQA) looks easy to score: compare the answer with the right one. But
# "Two." and "two" should both count, so the standard VQA scorer *normalizes* answers first: lower
# case, no punctuation, no "a", "an" or "the".
#
# Captions are harder: many different sentences describe the same picture. **CIDEr** compares the
# word sequences (1 to 4 words) of a caption with those of the reference captions. Each sequence is
# weighted by how rare it is across all references, so "a red circle" counts for more than "the".
# Our CIDEr-lite keeps that idea and drops the length penalty and clipping of the full CIDEr-D; it
# is 10 for a caption equal to its reference and 0 for one with no shared words. This becomes
# `omni/eval/tasks/vqa_mini.py`.

# %% tags=["export=omni/eval/tasks/vqa_mini.py"]
import math
import re
from collections import Counter

MODEL_KINDS, GROUP = {"image"}, "vision"


def normalize_answer(text):
    """Lower case, no punctuation, no articles, single spaces."""
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return " ".join(w for w in words if w not in {"a", "an", "the"})


def ngram_counts(text, n):
    """Counter of the n-word sequences in a normalized text."""
    words = normalize_answer(text).split()
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))

# %% [markdown]
# CIDEr-lite weights each word sequence by how often it appears times how rare it is across the
# references, then compares the weighted vectors by their angle (cosine similarity).

# %% tags=["export=omni/eval/tasks/vqa_mini.py"]


def tfidf(counts, df, n_docs):
    """Weight each n-gram count by how rare the n-gram is across the references."""
    return {g: c * math.log(n_docs / df.get(g, 1) + 1) for g, c in counts.items()}


def cosine(v, w):
    """Cosine similarity of two sparse vectors (dicts)."""
    norm = math.sqrt(sum(x * x for x in v.values()) * sum(x * x for x in w.values()))
    return sum(x * w.get(g, 0.0) for g, x in v.items()) / norm if norm else 0.0


def cider_lite(candidates, references):
    """Mean over captions and n = 1..4 of the TF-IDF cosine with its references, times 10."""
    total = 0.0
    for n in range(1, 5):
        docs = [set().union(*(ngram_counts(r, n) for r in refs)) for refs in references]
        df = Counter(g for doc in docs for g in doc)
        for cand, refs in zip(candidates, references, strict=True):
            v = tfidf(ngram_counts(cand, n), df, len(docs))
            total += sum(cosine(v, tfidf(ngram_counts(r, n), df, len(docs))) for r in refs) / len(
                refs)
    return 10 * total / (4 * len(candidates))

# %% [markdown]
# The task asks Chapter 13's question types about scenes the model never saw (seeds from
# 10,000,000 up), and asks for a caption of each.

# %% tags=["export=omni/eval/tasks/vqa_mini.py"]


def run(bundle, n=None):
    """{"vqa_mini": accuracy, "caption_cider_mini": CIDEr-lite} on held-out shape scenes."""
    from omni.data.multimodal.collate import to_images
    from omni.data.multimodal.image_text import make_scene
    from omni.vision.vlm import answer

    device = next(bundle.model.parameters()).device
    right, total, captions, refs = 0, 0, [], []
    for i in range(n or 50):
        scene = make_scene(10**7 + i)
        image = {"image": to_images([scene["image"]], bundle.cfg.vision.image_size).to(device)}
        for qa in scene["qa"]:
            said = answer(bundle.model, bundle.tok, image, f"<|image|>{qa['q']}")
            right, total = right + (normalize_answer(said) == normalize_answer(qa["a"])), total + 1
        captions.append(answer(bundle.model, bundle.tok, image, "<|image|>caption:", 24))
        refs.append([scene["caption"]])
    return {"vqa_mini": right / total, "caption_cider_mini": cider_lite(captions, refs)}

# %% [markdown]
# Try the scorers on made-up answers, then on Chapter 13's model if you have it. Its smoke run
# learned to answer questions but never to caption, so its CIDEr-lite is near zero: a metric only
# means something for an ability the model was trained for.

# %%
from omni.eval.tasks.vqa_mini import cider_lite, normalize_answer

print(normalize_answer("Two."), "==", normalize_answer("two"))
reference = [["a red circle at the top left and a blue square at the bottom right"]] * 3
for caption in ["a red circle at the top left and a blue square at the bottom right",
                "a blue square and a red circle", "a green triangle"]:
    print(f"CIDEr-lite {cider_lite([caption] * 3, reference):5.2f}  {caption}")
if "ch13-smoke" in OTHERS:
    image_model = load_bundle(OTHERS["ch13-smoke"])
    print("ch13-smoke:", run_task(image_model, "vqa-mini", n=5 if SMOKE else 50)["scores"])

# %% [markdown]
# ## 6. Hearing and speaking
#
# *Speech in* is scored with the word error rate (WER) from Chapter 14: substitutions, deletions and
# insertions over the number of reference words. The task works for both kinds of Chapter 14 model:
# the speech-in language model and the speech recognizer. The smoke run uses held-out tone
# utterances; the full run reads a LibriSpeech test subset through the same function. This becomes
# `omni/eval/tasks/wer_librispeech_mini.py`.

# %% tags=["export=omni/eval/tasks/wer_librispeech_mini.py"]
from omni.data.multimodal.audio_text import load_audio_records, synthetic

MODEL_KINDS, GROUP = {"audio", "asr"}, "speech_in"


def records_for(cfg, n, path=None):
    """n held-out utterances: from a .jsonl of LibriSpeech-style records, or synthetic tones."""
    if path:
        return load_audio_records(path)[:n]
    source = cfg.data.path if str(cfg.data.path).startswith("synthetic:") else "synthetic:tones"
    return [synthetic(source, 10**7 + i) for i in range(n)]


def run(bundle, n=None, path=None):
    """{"wer": word error rate} of the model's transcripts."""
    records = records_for(bundle.cfg, n or 64, path)
    if bundle.kind == "asr":
        from omni.audio.asr import evaluate_wer
        return {"wer": evaluate_wer(bundle.model, records)[0]}
    from omni.audio.speech_lm import speech_wer
    window = bundle.cfg.audio.window_seconds
    return {"wer": speech_wer(bundle.model, bundle.tok, records, window)[0]}

# %% [markdown]
# *Speech out* is harder to score: there is no single right waveform. A common proxy is
# **intelligibility**: let a speech recognizer transcribe what the model said, and compute the WER
# against the text it meant to say. The number mixes the two models' errors. So the task also
# transcribes the clean reference voice: `asr_wer_reference` is the recognizer's own floor. If the
# recognizer cannot read clean speech, the main number means nothing. This becomes
# `omni/eval/tasks/tts_intelligibility.py`.

# %% tags=["export=omni/eval/tasks/tts_intelligibility.py"]
import random
from pathlib import Path

import torch

from omni.audio.wer import wer
from omni.core.paths import REPO_ROOT

MODEL_KINDS, GROUP = {"speech-out"}, "speech_out"
DEFAULT_ASR = REPO_ROOT / "runs" / "ch14-smoke" / "checkpoints" / "last"


@torch.no_grad()
def run(bundle, n=None, asr=None):
    """{"asr_wer": WER on the model's speech, "asr_wer_reference": WER on the clean voice}."""
    from omni.audio.asr import transcribe
    from omni.audio.streaming import generate_offline
    from omni.data.multimodal.synth_speech import instruction_pair, speak
    from omni.eval.harness import load_bundle

    asr = Path(asr or DEFAULT_ASR)
    if not (asr / "model.safetensors").exists():
        raise LookupError(f"needs a speech recognizer checkpoint (Chapter 14), such as {asr}")
    recognizer = load_bundle(asr).model
    texts = [instruction_pair(random.Random(10**7 + i))[1] for i in range(n or 20)]
    waves = [bundle.model.codec.decode(generate_offline(
        bundle.model, bundle.tok.encode(t))[None].cpu())[0] for t in texts]
    clean = [torch.as_tensor(speak(t)) for t in texts]
    return {"asr_wer": wer(texts, transcribe(recognizer, waves)),
            "asr_wer_reference": wer(texts, transcribe(recognizer, clean))}

# %% [markdown]
# `run_task` turns the `LookupError` into "skipped", with its message. Here is the harness on
# whatever speech models you have. With the smoke models, the recognizers read held-out tone speech
# perfectly (WER 0). But Chapter 14's recognizer was trained on a different tone timing, and it
# cannot read the built-in voice even when clean (reference WER 1.0). So its verdict on Chapter 17's
# speech says nothing: always score the judge on references first.

# %%
for name in ("ch14-smoke", "ch14-speech-lm", "ch17-smoke"):
    if name in OTHERS:
        speech = load_bundle(OTHERS[name])
        task = "tts-intelligibility" if speech.kind == "speech-out" else "wer-librispeech-mini"
        print(f"{name} ({speech.kind}): {run_task(speech, task, n=4 if SMOKE else None)}")

# %% [markdown]
# ## 7. Audio and video together
#
# `avqa-mini` asks Chapter 15's questions about held-out clips: what shape, what color, how many
# beeps. Answering needs both the frames and the sound. This becomes
# `omni/eval/tasks/avqa_mini.py`.

# %% tags=["export=omni/eval/tasks/avqa_mini.py"]
MODEL_KINDS, GROUP = {"video"}, "omni"


def run(bundle, n=None):
    """{"avqa_mini": accuracy} on held-out clips."""
    from omni.data.multimodal.video_text import make_clip
    from omni.video.avlm import av_accuracy

    clips = [make_clip(10**7 + i) for i in range(n or 20)]
    return {"avqa_mini": av_accuracy(bundle.model, bundle.tok, clips, bundle.cfg)["all"]}

# %% [markdown]
# Score Chapter 15's model if you have it.

# %%
if "ch15-smoke" in OTHERS:
    print("ch15-smoke:", run_task(load_bundle(OTHERS["ch15-smoke"]), "avqa-mini",
                                  n=2 if SMOKE else None)["scores"])

# %% [markdown]
# ## 8. Latency and memory
#
# A model that scores well but answers in ten seconds is not usable for conversation. We measure:
#
# - **Time to first token:** from the request to the first new token; it includes reading the
#   prompt.
# - **Tokens per second:** the speed of writing after that.
# - **Peak memory:** on a GPU, PyTorch's own counter; on a CPU, the process's peak resident memory.
#
# Warm up first: the first call pays one-time costs, such as memory allocation and kernel setup.
# Report a median over several runs, not the best one. This becomes `omni/eval/latency.py`.

# %% tags=["export=omni/eval/latency.py"]
import statistics
import sys
import time

import torch

from omni.core.device import DEVICE


def peak_memory_mb(device=DEVICE):
    """Peak memory so far: CUDA's allocator counter, or the process's peak resident size."""
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2**20
    try:
        import resource
    except ImportError:  # Windows has no resource module
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, else KiB


@torch.no_grad()
def generation_latency(model, prompt_ids, new_tokens=32, runs=3):
    """{"first_token_ms", "tokens_per_s"}: medians over runs, after one warm-up run."""
    device = next(model.parameters()).device
    firsts, speeds = [], []
    for i in range(runs + 1):
        start, cache = time.perf_counter(), model.new_cache()
        logits, _ = model(torch.tensor([prompt_ids], device=device), cache=cache)
        token = logits[:, -1:].argmax(-1)
        first = time.perf_counter()
        for _ in range(new_tokens - 1):
            logits, _ = model(token, cache=cache)
            token = logits[:, -1:].argmax(-1)
        if i:  # skip the warm-up run
            firsts.append(first - start)
            speeds.append((new_tokens - 1) / (time.perf_counter() - first))
    return {"first_token_ms": 1000 * statistics.median(firsts),
            "tokens_per_s": statistics.median(speeds)}

# %% [markdown]
# Measure the base model with a 32-token prompt.

# %%
from omni.eval.latency import generation_latency, peak_memory_mb

latency = generation_latency(bundles["base"].model, list(range(1, 33)), runs=1 if SMOKE else 3)
print({k: round(v, 1) for k, v in latency.items()}, f"peak memory {peak_memory_mb():.0f} MB")

# %% [markdown]
# ## 9. Did the test leak into training?
#
# If test questions appear in the training data, a model can score well by memory. Chapter 07
# removed documents that share a 13-word sequence with any test text before training. Here we
# check the other direction, after the fact: which test items share a sequence with the training
# corpus? Short test items need a shorter n; we use 8 words. Report the share of contaminated
# items next to the score, and the score without them. This becomes `omni/eval/contamination.py`.

# %% tags=["export=omni/eval/contamination.py"]
from omni.data.pipeline.decontam import ngrams


def contaminated_items(test_texts, corpus_lines, n=8):
    """Indices of test texts that share an n-word sequence with any line of the corpus."""
    seen = set()
    for line in corpus_lines:
        seen |= ngrams(line, n)
    return [i for i, text in enumerate(test_texts) if not seen.isdisjoint(ngrams(text, n))]


def contamination_report(test_texts, corpus_path, n=8, max_lines=None):
    """{"items", "contaminated", "share", "indices"} for a test set against a text corpus."""
    with open(corpus_path, encoding="utf-8", errors="replace") as f:
        lines = [line for i, line in enumerate(f) if max_lines is None or i < max_lines]
    bad = contaminated_items(test_texts, lines, n)
    return {"items": len(test_texts), "contaminated": len(bad),
            "share": len(bad) / max(1, len(test_texts)), "indices": bad}

# %% [markdown]
# Check `core-mini` against the web text that Chapter 06 trained on, then plant a leak to see that
# the check catches it.

# %%
import tempfile

from omni.eval.contamination import contamination_report
from omni.eval.tasks.core_mini import load_items

tests = [f"{item['context']} {item['choices'][item['answer']]}" for item in load_items()]
corpus = "../../data/samples/text/fineweb_edu_sample.txt"
print("core-mini vs. training text:", contamination_report(tests, corpus, n=8)["share"])
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
    f.write("Some notes. Plants make their food through photosynthesis, as every child learns.\n")
print("after planting a leak:", contamination_report(tests, f.name, n=4))

# %% [markdown]
# ## 10. The report card
#
# The harness's results become two files:
#
# - `eval.json`: the scores, grouped as the report card schema wants (text, vision, speech in,
#   speech out, omni), plus latency. The capstone's `build_report` (`omni/core/report.py`) merges
#   it into `report.json` and checks it against the schema.
# - `report.md`: a table for people, with every skipped task and its reason.
#
# A group with no task that fit stays empty rather than zero: "not measured" and "scored zero" are
# different facts. This becomes `omni/eval/report.py`.

# %% tags=["export=omni/eval/report.py"]
import json
from pathlib import Path

GROUPS = ("text", "vision", "speech_in", "speech_out", "omni")


def eval_card(results, latency=None):
    """{"scores": {group: {metric: value}}, "latency": {...}} from run_tasks results."""
    scores = {group: {} for group in GROUPS}
    for result in results.values():
        if "scores" in result:
            scores[result["group"]].update(result["scores"])
    card = {"scores": scores, "latency": {"first_audio_ms": None, **(latency or {})}}
    return card


def markdown_table(results):
    """A table of every task: its metrics, or why it was skipped."""
    rows = ["| Task | Result | Seconds |", "|---|---|---|"]
    for name, result in results.items():
        if "skipped" in result:
            rows.append(f"| {name} | skipped: {result['skipped']} | |")
        else:
            shown = ", ".join(f"{k} {v:.3f}" for k, v in result["scores"].items())
            rows.append(f"| {name} | {shown} | {result['seconds']:.1f} |")
    return "\n".join(rows)


def write_reports(results, out_dir, latency=None):
    """Write eval.json and report.md to out_dir; return the eval card."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    card = eval_card(results, latency)
    (out_dir / "eval.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(markdown_table(results) + "\n", encoding="utf-8")
    return card

# %% [markdown]
# The full report card describes a whole speedrun, and the schema requires a first-audio latency.
# `full_report` fills in what an evaluation knows, takes the rest as arguments, and validates. A
# model that cannot speak has no first-audio latency, so it gets `eval.json` and `report.md` only.

# %% tags=["export=omni/eval/report.py"]


def full_report(card, run_dir, **fields):
    """A schema-checked report.json in run_dir, from an eval card plus any extra fields."""
    from omni.core.report import build_report

    run_dir = Path(run_dir)
    (run_dir / "eval.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    latency = {k: v for k, v in card["latency"].items() if v is not None}
    if "first_audio_ms" not in latency:
        raise ValueError("report.json needs latency.first_audio_ms: evaluate a speaking model")
    defaults = {"tier": "custom", "seed": 0, "config_sha": "0" * 64, "wall_clock_hours": 0.0,
                "latency": latency}
    return build_report(run_dir, **{**defaults, **fields})

# %% [markdown]
# Evaluate the fine-tuned model on every task, and write its report.

# %%
from omni.eval.harness import run_tasks
from omni.eval.report import markdown_table, write_reports

results = run_tasks(bundles["chat"], n=4 if SMOKE else None)
card = write_reports(results, "../../runs/ch22-eval/chat", latency)
print(markdown_table(results))

# %% [markdown]
# ## 11. Reading results honestly
#
# A score on 40 questions is a measurement with noise. Before you claim that one model beats
# another, ask three questions:
#
# 1. **How wide is the uncertainty?** With 40 items, one more right answer moves accuracy by 2.5
#    points. A **bootstrap** estimate shows the spread: resample the items with replacement many
#    times and look at the middle 95% of the scores (exercise ch22.e2).
# 2. **Does it hold across seeds?** Chapter 12 saw greedy accuracy move from −2 to +19 points with
#    the seed alone. Run at least three seeds before trusting a gain of a few points.
# 3. **Is it the same test?** Same items, same prompt format, same normalization. A different
#    prompt can move small models by more than a whole method does.
#
# Here is how much the base model's `core-mini` score would move if the test had been drawn a little
# differently.

# %%
from omni.eval.tasks.core_mini import choice_logprob

items = load_items()[:10] if SMOKE else load_items()
correct = []
for item in items:
    scores = [choice_logprob(bundles["base"].model, bundles["base"].tok, item["context"], c)
              for c in item["choices"]]
    correct.append(scores.index(max(scores)) == item["answer"])
rng = random.Random(0)
resampled = sorted(sum(rng.choices(correct, k=len(correct))) / len(correct) for _ in range(1000))
print(f"core-mini {sum(correct) / len(correct):.0%}; 95% of resampled tests score between "
      f"{resampled[25]:.0%} and {resampled[974]:.0%}")

# %% [markdown]
# ## 12. One command
#
# `omni eval` runs the harness on a checkpoint and writes both reports next to it:
#
# ```bash
# omni eval --ckpt runs/ch11-sft-smoke/checkpoints/last
# omni eval --ckpt runs/ch13-smoke/checkpoints/last --tasks vqa-mini --n 20
# omni eval --config chapters/ch12_pref_rl/configs/eval.toml --ckpt runs/ch12-grpo-smoke/checkpoints/policy
# ```
#
# A config's `eval.tasks` picks the tasks, and its `data.path` points file-based tasks at real
# data (such as the GSM8K test set). The function below does the same for `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Evaluate a checkpoint on every task that fits it; print and save the report."""
    import argparse

    from omni.eval.harness import load_bundle, run_tasks
    from omni.eval.report import markdown_table, write_reports

    parser = argparse.ArgumentParser(description="Chapter 22: evaluation")
    parser.add_argument("--ckpt", required=True, help="a checkpoint folder")
    parser.add_argument("--tasks", default=None, help="comma-separated task names (default: all)")
    parser.add_argument("--n", type=int, default=None, help="items per task (default: each task's)")
    parser.add_argument("--out", default=None, help="folder for eval.json and report.md")
    args = parser.parse_args(argv)
    bundle = load_bundle(args.ckpt)
    results = run_tasks(bundle, args.tasks.split(",") if args.tasks else None, args.n)
    write_reports(results, args.out or f"{args.ckpt}/../../eval")
    print(f"{bundle.kind} model {args.ckpt}\n{markdown_table(results)}")

# %% [markdown]
# Run it here on the base model, with a few items per task.

# %%
main(["--ckpt", str(BASE), "--n", "2" if SMOKE else "8", "--out", "../../runs/ch22-eval/base"])

# %% [markdown]
# **Expected output** (Chapter 06's smoke model; times vary)
#
# ```text
# text model ../../runs/ch06-smoke/checkpoints/last
# | Task | Result | Seconds |
# |---|---|---|
# | core-mini | core_mini 0.250 | 0.1 |
# ...
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | A big jump from a small change | Noise: few items, one seed | Bootstrap intervals; three seeds; more items |
# | Great scores that do not show in use | Test data leaked into training | Run the contamination check; deduplicate before training (Chapter 07) |
# | Two papers disagree about the same model | Different prompts, few-shot examples or normalization | Fix the prompt format; report it with the score |
# | Generated code harms your machine | It ran unisolated | Separate process, empty folder, time limit; containers for untrusted models |
# | A zero for a task the model cannot do | The harness ran a task that does not fit | Skip it with a reason; never average it in |
# | Latency looks great once, then not | The first run was measured, or only the best run was kept | Warm up; report medians |

# %% [markdown]
# ## Scale-up path
#
# - **Real benchmarks:** point the tasks at real test sets with `data.path` (GSM8K test, a
#   LibriSpeech test-clean subset, a VQA validation subset), keeping each test set's license card.
# - **Standard harnesses:** for comparisons with published numbers, run lm-evaluation-harness or
#   lmms-eval next to ours (bonus 01 and 02) and report both, labeled.
# - **Judges:** open-ended chat quality needs a judge model; exercise ch22.e3 shows its biases.

# %% [markdown]
# ## Recap
#
# - One harness loads any checkpoint, finds its kind, and runs only the tasks that fit it.
# - Base models answer multiple choice through likelihood, not through generated letters.
# - Generated code runs in a separate, isolated, time-limited process.
# - Scores without uncertainty, seeds and a contamination check are easy to over-read.
# - The report card keeps "not measured" apart from "scored zero".

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** add a task to the harness.
# 2. **Core:** compute a bootstrap confidence interval.
# 3. **Stretch:** build a model-as-judge and measure its position bias.
#
# ## Further reading
#
# - [Evaluation](../../docs/resources.md#11-evaluation): benchmark suites, harnesses and their
#   pitfalls.
# - [Fully open model recipes](../../docs/resources.md#3-fully-open-model-recipes-weights-data-code-logs):
#   how open projects report and compare their evaluations.
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): what
#   omni papers measure, and how.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
