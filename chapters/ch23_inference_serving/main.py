# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 23: Inference, quantization and serving
#
# **In one sentence:** you will make a trained model fast and small enough to talk to, and serve it
# behind a local web page that listens, answers and speaks as it thinks.
#
# **Everyday analogy:** a restaurant kitchen. Cooking one dish at a time is slow; good kitchens cook
# several orders together, start serving the first course early, and keep ingredients compact.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Browser: mic, image, text] --> B[Server]
#     B --> C[Engine: batched decode, key-value cache]
#     C --> D[Text, streamed]
#     D --> E[Talker and codec]
#     E --> F[Audio, streamed]
#     F --> A
#     G[Quantized weights] --> C
#     H[Speculative decoding] --> C
#     classDef io fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,B io
#     class C,E,G,H model
#     class D,F out
# ```
#
# Training made a model that works. Using it is a different job: answers must start fast, many
# requests must share one machine, and the weights must fit in memory. This chapter builds each
# part from scratch on top of Chapter 06's key-value cache and Chapter 17's streaming Talker.

# %% [markdown]
# > ⚠️ **Responsible use:** this server speaks with built-in synthetic voices only, and it has no
# > way to upload a voice to imitate. Keep it that way: never clone a real person's voice without
# > their explicit consent, and label generated speech as generated. The server listens on your own
# > computer only (`127.0.0.1`) and has no login; do not expose it to a network as it is.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | batch requests with padding masks, stream text and audio, speed decoding up with a draft model, quantize weights to 8 and 4 bits, and serve a voice demo |
# | **You need** | Chapter 06 (the key-value cache), Chapter 17 (the Talker) and Chapter 22 (evaluation) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 2 minutes on a laptop CPU. The demo runs on a laptop. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We use Chapter 06's base model and Chapter 11's fine-tuned model, made now if missing, and
# Chapter 17's speaking model if you have it.

# %%
import os
import time
from pathlib import Path

import torch

from omni.core.checkpoint import find_checkpoint
from omni.core.config import load_config
from omni.eval.harness import load_bundle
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
SPEAKER = RUNS / "ch17-smoke/checkpoints/last"
if not find_checkpoint(BASE):
    BASE = make(pretrain_modern, "../ch06_modern_arch/configs/smoke.toml", [])
if not find_checkpoint(CHAT):
    CHAT = make(sft, "../ch11_sft_lora/configs/smoke.toml", [f"train.init_from={BASE.resolve()}"])
base, chat = load_bundle(BASE), load_bundle(CHAT)
print(f"base: {BASE}\nchat: {CHAT}\nspeaker: {SPEAKER if find_checkpoint(SPEAKER) else 'none'}")

# %% [markdown]
# ## 1. The latency path
#
# When you ask a voice assistant something, the time until you hear an answer adds up along a path:
#
# | Step | What takes time | Lever in this chapter |
# |---|---|---|
# | Read the question | one forward pass over the prompt ("prefill") | batching, quantization |
# | First text token | that pass, plus sampling | key-value cache |
# | More text | one pass per token ("decode") | batching, speculative decoding, quantization |
# | First audio | the Talker's first frames, then the codec decoder | streaming (Chapter 17) |
#
# Decoding one token at a time reads every weight once per token, so it is limited by memory
# speed, not arithmetic. That is why smaller weights (quantization) and more tokens per read
# (batching, speculation) both help.

# %% [markdown]
# ## 2. Batched decoding with a padding mask
#
# Serving several requests at once reads the weights once for all of them. But prompts differ in
# length. We pad them on the left (**left padding**), so every prompt ends at the same position and the next tokens
# line up. Two details make it exact:
#
# - Padding must be invisible. A mask lets each token attend only to real tokens, never to padding.
#   A padding position may attend to itself, so its softmax is not empty.
# - Positions: with left padding, a prompt starts at a later position than it would alone. Rotary
#   positions (Chapter 06) only depend on the *distance* between tokens, so the shift changes
#   nothing.
#
# Chapter 06's model builds its own causal mask, so the engine runs its blocks with an extra padding
# mask. The result: each row's tokens are identical to generating that prompt alone, which the
# tests check. This becomes `omni/infer/engine.py`.

# %% tags=["export=omni/infer/engine.py"]
import torch


def forward_masked(model, ids, cache, real):
    """Chapter 06's forward pass with a padding mask; real (B, keys so far) marks real tokens."""
    if model.pos_emb is not None:
        raise ValueError("batched decoding needs rotary positions (model.pos = 'rope')")
    pos, new = cache.length, ids.shape[1]
    keys = torch.arange(pos + new, device=ids.device)
    self_only = keys[None, :] == (pos + torch.arange(new, device=ids.device))[:, None]
    mask = (real[:, None, None, :] | self_only[None, None]).contiguous()  # (B, 1, new, keys)
    x = model.tok_emb(ids)
    for i, block in enumerate(model.blocks):
        x, cache.layers[i], _ = block(x, pos, cache.layers[i], mask)
    return model.head(model.norm(x))


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens, stop_id=None):
    """Greedy answers to several prompts at once: a list of new-token lists."""
    device = next(model.parameters()).device
    width = max(len(p) for p in prompts)
    ids = torch.zeros(len(prompts), width, dtype=torch.long, device=device)
    real = torch.zeros(len(prompts), width, dtype=torch.bool, device=device)
    for row, p in enumerate(prompts):
        ids[row, width - len(p):], real[row, width - len(p):] = torch.tensor(p), True
    cache, out = model.new_cache(), [[] for _ in prompts]
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    logits = forward_masked(model, ids, cache, real)
    for _ in range(max_new_tokens):
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        for row in range(len(prompts)):
            if not done[row]:
                out[row].append(int(token[row]))
        done |= (token[:, 0] == stop_id) if stop_id is not None else done
        if done.all():
            break
        real = torch.cat([real, torch.ones_like(token, dtype=torch.bool)], dim=1)
        logits = forward_masked(model, token, cache, real)
    return [row[:row.index(stop_id) + 1] if stop_id in row else row for row in out]

# %% [markdown]
# Check it: three prompts of different lengths, batched, against one at a time.

# %%
from omni.infer.engine import generate_batch


@torch.no_grad()
def greedy_alone(model, prompt, n):
    """Chapter 06's way: one prompt, its own cache, the most likely token each step."""
    cache, device = model.new_cache(), next(model.parameters()).device
    logits, out = model(torch.tensor([prompt], device=device), cache=cache)[0], []
    for _ in range(n):
        out.append(int(logits[0, -1].argmax()))
        logits = model(torch.tensor([[out[-1]]], device=device), cache=cache)[0]
    return out


prompts = [base.tok.encode(t) for t in ("The history of", "Water is", "In the year 1900, the")]
batched = generate_batch(base.model, prompts, 12)
alone = [greedy_alone(base.model, p, 12) for p in prompts]
print("batched equals one at a time:", batched == alone)
print(repr(base.tok.decode(prompts[2] + batched[2])))

# %% [markdown]
# ## 3. Serving many requests
#
# A server receives requests one by one. Grouping them pays off twice: the weights are read once per
# step for the whole batch, and short prompts waste little padding if requests of similar length go
# together. `Batcher` sorts waiting requests by length, cuts them into batches, runs each, and gives
# every answer back in the order the requests came.
#
# Production engines go further with **continuous batching**: a finished request leaves the batch
# at once and a waiting one takes its seat, so no row idles until the longest answer ends (bonus
# 01). This becomes `omni/infer/batching.py`.

# %% tags=["export=omni/infer/batching.py"]
import time

from omni.infer.engine import generate_batch


class Batcher:
    """Collects prompts, runs them in batches of similar length, and returns answers in order."""

    def __init__(self, model, batch_size=8, max_new_tokens=32, stop_id=None):
        self.model, self.batch_size, self.max_new, self.stop = model, batch_size, max_new_tokens, \
            stop_id
        self.waiting = []

    def submit(self, prompt):
        """Queue a prompt (token ids); returns its request number."""
        self.waiting.append(prompt)
        return len(self.waiting) - 1

    def run(self):
        """Answer every waiting prompt; returns (answers in request order, tokens per second)."""
        order = sorted(range(len(self.waiting)), key=lambda i: len(self.waiting[i]))
        answers, start = [None] * len(self.waiting), time.perf_counter()
        for i in range(0, len(order), self.batch_size):
            chunk = order[i:i + self.batch_size]
            outs = generate_batch(self.model, [self.waiting[j] for j in chunk], self.max_new,
                                  self.stop)
            for j, out in zip(chunk, outs, strict=True):
                answers[j] = out
        seconds, self.waiting = time.perf_counter() - start, []
        return answers, sum(len(a) for a in answers) / seconds

# %% [markdown]
# Answer 16 prompts with batches of 1, 4 and 16, and compare throughput. On a laptop CPU the gain
# is modest; on a GPU, where one token's work leaves most of the chip idle, it is large.

# %%
from omni.infer.batching import Batcher

texts = ["The history of", "Water is", "Many students", "The sun", "In science,", "A good"] * 3
for size in (1, 4, 16):
    batcher = Batcher(base.model, batch_size=size, max_new_tokens=8 if SMOKE else 24)
    for text in texts[:16]:
        batcher.submit(base.tok.encode(text))
    answers, speed = batcher.run()
    print(f"batch size {size:>2}: {speed:7.0f} tokens per second")

# %% [markdown]
# ## 4. Streaming text and speech
#
# A spoken answer has two streams. The Thinker writes text tokens; Chapter 17's Talker turns the
# answer into codec frames, and the codec decoder into audio. The server should send each piece as
# soon as it exists, as *events*:
#
# - `text.delta`: new text, token by token;
# - `audio.delta`: a chunk of audio samples;
# - `turn.done`: the end, with the time to the first token and to the first audio.
#
# `stream_turn` produces them in a guaranteed order: all text first, then audio, then `turn.done`.
# Our Talker reads the whole answer, so speech can only start after the text ends; Qwen2.5-Omni
# starts its Talker after a few tokens instead. A `stop` callable lets the server interrupt between
# any two events. This becomes `omni/infer/streaming.py`.

# %% tags=["export=omni/infer/streaming.py"]
import time

import torch

from omni.audio.streaming import stream_audio
from omni.train.chat_template import encode_chat


@torch.no_grad()
def text_tokens(model, tok, prompt, max_new_tokens=32, chat=False):
    """Yield the greedy answer's text, one token at a time, with the key-value cache."""
    ids = (encode_chat(tok, [{"role": "user", "content": prompt}], True)[0] if chat
           else tok.encode(prompt) or [tok.special["<|eos|>"]])
    stops = {tok.special["<|eos|>"], tok.special["<|im_end|>"]}
    device, cache, out, shown = next(model.parameters()).device, model.new_cache(), [], ""
    logits, _ = model(torch.tensor([ids], device=device), cache=cache)
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        if token in stops:
            return
        out.append(token)
        text = tok.decode(out).rstrip("\ufffd")  # hold back half of a multi-byte character
        if text != shown:
            yield text[len(shown):]
            shown = text
        logits, _ = model(torch.tensor([[token]], device=device), cache=cache)

# %% [markdown]
# `stream_turn` wraps the text stream, then the audio stream, and checks `stop` before each event.

# %% tags=["export=omni/infer/streaming.py"]


def stream_turn(model, tok, prompt, speak=False, max_new_tokens=32, chat=False,
                stop=lambda: False, clock=time.perf_counter, max_frames=200):
    """Yield ("text.delta", str), then ("audio.delta", samples), then ("turn.done", latency)."""
    start, first_token, first_audio, words = clock(), None, None, []
    thinker = model.thinker if speak else model
    for piece in text_tokens(thinker, tok, prompt, max_new_tokens, chat):
        if stop():
            break
        first_token = first_token if first_token is not None else clock() - start
        words.append(piece)
        yield "text.delta", piece
    interrupted = stop()
    if speak and not interrupted:
        answer = "".join(words).strip() or prompt
        for chunk in stream_audio(model, model.codec, tok.encode(answer), max_frames=max_frames):
            if stop():
                interrupted = True
                break
            first_audio = first_audio if first_audio is not None else clock() - start
            yield "audio.delta", chunk.numpy()
    ms = {"first_token": None if first_token is None else 1000 * first_token,
          "first_audio": None if first_audio is None else 1000 * first_audio}
    yield "turn.done", {"latency_ms": ms, "interrupted": interrupted}

# %% [markdown]
# Stream a turn from the fine-tuned model, and from Chapter 17's speaking model if you have it.

# %%
from omni.infer.streaming import stream_turn

events = list(stream_turn(chat.model, chat.tok, "Say moon three times.", chat=True))
print("events:", [kind for kind, _ in events][:6], "...", events[-1])
print("text:", repr("".join(data for kind, data in events if kind == "text.delta")))
if find_checkpoint(SPEAKER):
    speaker = load_bundle(SPEAKER)
    kinds = [kind for kind, _ in stream_turn(speaker.model, speaker.tok, "opposite of up",
                                             speak=True, max_new_tokens=4)]
    print("speaking model:", kinds.count("text.delta"), "text events,",
          kinds.count("audio.delta"), "audio events, then", kinds[-1])

# %% [markdown]
# ## 5. Speculative decoding
#
# A small **draft model** guesses the next k tokens, one by one, cheaply. The big **target model**
# then checks all k guesses in a single forward pass. It keeps the guesses up to the first one it
# disagrees with, and adds its own token there. With greedy decoding the output is exactly what the
# target alone would write, because every kept token is the target's own choice. The speed-up
# depends on how often the draft guesses right.
#
# For a draft we use the target's own first block plus its output layer (**early exit**): no extra
# training, and a natural partner because it shares the target's embeddings. A draft trained to
# imitate the target guesses far better (exercise ch23.e3). This becomes `omni/infer/speculative.py`.

# %% tags=["export=omni/infer/speculative.py"]
import torch
import torch.nn as nn


class EarlyExit(nn.Module):
    """A draft model: the target's first n blocks, then its final norm and output layer."""

    def __init__(self, target, n_blocks=1):
        super().__init__()
        self.target, self.n = target, n_blocks

    def forward(self, ids):
        """ids (B, T) -> (logits, None), using only the first n blocks."""
        x = self.target.tok_emb(ids)
        for block in self.target.blocks[:self.n]:
            x = block(x)[0]
        return self.target.head(self.target.norm(x)), None


@torch.no_grad()
def speculative_generate(target, draft, prompt, max_new_tokens, k=4):
    """Greedy decoding of target, sped up by draft guesses; returns (tokens, stats)."""
    device = next(target.parameters()).device
    seq, calls, accepted = list(prompt), 0, 0
    while len(seq) - len(prompt) < max_new_tokens:
        guess = []
        for _ in range(k):  # the draft guesses k tokens, one at a time
            logits = draft(torch.tensor([seq + guess], device=device))[0]
            guess.append(int(logits[0, -1].argmax()))
        logits = target(torch.tensor([seq + guess], device=device))[0][0]  # one target pass
        calls += 1
        choice = logits[len(seq) - 1:].argmax(dim=-1).tolist()  # target's token at each place
        n = next((i for i in range(k) if guess[i] != choice[i]), k)
        accepted += n
        seq += guess[:n] + [choice[n]]  # kept guesses, then the target's own next token
    new = seq[len(prompt):len(prompt) + max_new_tokens]
    return new, {"target_calls": calls, "accepted_per_call": accepted / calls}

# %% [markdown]
# The result must equal the target's own greedy answer; the interesting number is how many target
# passes it saved.

# %%
from omni.infer.speculative import EarlyExit, speculative_generate

prompt, n = base.tok.encode("The history of the"), 8 if SMOKE else 24
fast, stats = speculative_generate(base.model, EarlyExit(base.model, 1), prompt, n, k=4)
print("same as the target alone:", fast == greedy_alone(base.model, prompt, n))
print(f"{n} tokens in {stats['target_calls']} target passes instead of {n}; "
      f"{stats['accepted_per_call']:.1f} draft guesses kept per pass")

# %% [markdown]
# ## 6. Quantization: smaller weights
#
# Weights in 32 bits take 4 bytes each. **Weight-only quantization** stores them in fewer bits and
# turns them back into floats inside each layer, just before the matrix product:
#
# - **int8, per output row:** divide each row by its largest absolute value over 127, round to an
#   integer from −127 to 127. One float scale per row.
# - **int4, per group of 128:** the same within each group of 128 inputs, with integers from −8 to
#   7, two packed into one byte. Smaller groups follow the weights' range more closely, at the cost
#   of more scales.
#
# The rounding error of each weight is at most half a step. With int8 that is tiny; with int4 it is
# noticeable. That is why 4-bit methods such as accurate post-training quantization (GPTQ) and
# activation-aware weight quantization (AWQ) choose each rounding more cleverly than the nearest. This becomes `omni/infer/quant.py`.

# %% tags=["export=omni/infer/quant.py"]
import torch
import torch.nn as nn

from omni.core.device import DEVICE


def quantize_int8(w):
    """(int8 weights, scale per row): w is close to q * scale."""
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
    return torch.round(w / scale).clamp(-127, 127).to(torch.int8), scale


def quantize_int4(w, group=128):
    """(packed uint8, scale per group): two 4-bit integers per byte, groups along the inputs."""
    out_f, in_f = w.shape
    g = w.reshape(out_f, in_f // group, group)
    scale = g.abs().amax(dim=2, keepdim=True).clamp(min=1e-12) / 7
    q = (torch.round(g / scale).clamp(-8, 7) + 8).to(torch.uint8).reshape(out_f, in_f)
    return q[:, 0::2] | (q[:, 1::2] << 4), scale


def dequantize_int4(packed, scale, group=128):
    """Unpack two 4-bit integers per byte and scale each group back to floats."""
    q = torch.stack([packed & 15, packed >> 4], dim=2).reshape(packed.shape[0], -1)
    g = (q.float() - 8).reshape(q.shape[0], -1, group)
    return (g * scale).reshape(q.shape[0], -1)

# %% [markdown]
# `QuantLinear` replaces an `nn.Linear`: it keeps the small integers and scales as buffers, and
# rebuilds the float weight on each call. `quantize_model` swaps every linear layer except the
# output layer, whose weight Chapter 06 shares with the token embeddings. `model_bytes` measures
# the result.

# %% tags=["export=omni/infer/quant.py"]


class QuantLinear(nn.Module):
    """A linear layer with int8 or int4 weights, turned back into floats on each call."""

    def __init__(self, linear, mode="int8", group=128):
        super().__init__()
        self.mode, self.group = mode, group
        w = linear.weight.detach().float()
        q, scale = quantize_int8(w) if mode == "int8" else quantize_int4(w, group)
        self.register_buffer("q", q)
        self.register_buffer("scale", scale.to(torch.float16))
        self.bias = linear.bias

    def weight_float(self):
        """The approximate float weight."""
        if self.mode == "int8":
            return self.q.float() * self.scale.float()
        return dequantize_int4(self.q, self.scale.float(), self.group)

    def forward(self, x):
        """x @ W.T (+ bias), with W rebuilt from the integers."""
        y = x @ self.weight_float().to(x.dtype).T
        return y if self.bias is None else y + self.bias

# %% [markdown]
# `quantize_model` walks the model like Chapter 11's `add_lora`. `load_quantized` rebuilds such a
# model from a folder that `omni quantize` wrote, for Chapter 22's loader. `model_bytes` counts
# storage.

# %% tags=["export=omni/infer/quant.py"]


def quantize_model(model, mode="int8", group=128, skip=("head",)):
    """Replace linear layers (except those named in skip) with QuantLinear; returns the model."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or name in skip:
                continue
            if mode == "int8" or child.in_features % group == 0:  # int4 needs whole groups
                setattr(parent, name, QuantLinear(child, mode, group))
    return model


def load_quantized(ckpt, cfg, device=DEVICE):
    """A Chapter 22 bundle from a folder written by `omni quantize` (quant.json: mode, group)."""
    import json

    from omni.bench.harness import build_model
    from omni.cli.chat import CHAT_STAGES
    from omni.core.checkpoint import load_checkpoint
    from omni.eval.harness import Bundle
    from omni.tokenizers.bpe import BPETokenizer

    settings = json.loads((ckpt / "quant.json").read_text(encoding="utf-8"))
    model = quantize_model(build_model(cfg), settings["mode"], settings["group"])
    load_checkpoint(ckpt, model, restore_rng=False)
    kind = "chat" if cfg.train.stage in CHAT_STAGES else "text"
    return Bundle(kind, model.to(device).eval(), BPETokenizer.load(ckpt / "tokenizer.json"), cfg,
                  ckpt)


def model_bytes(model):
    """Bytes of all parameters and buffers (shared tensors count once)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            total += t.numel() * t.element_size()
    return total

# %% [markdown]
# Quantize copies of the fine-tuned model and measure what it costs: memory, how far the logits
# move, and the instruction-following score from Chapters 11 and 22. Our model is narrow, so int4
# uses groups of 64 here; layers whose width does not divide into groups stay in floats.

# %%
import copy

from omni.eval.harness import run_task
from omni.infer.quant import model_bytes, quantize_model

ids = torch.tensor([chat.tok.encode("Say moon three times.")], device=DEVICE)
reference = chat.model(ids)[0]
for mode in ("none", "int8", "int4"):
    model = chat.model if mode == "none" else quantize_model(copy.deepcopy(chat.model), mode, 64)
    drift = ((model(ids)[0] - reference).norm() / reference.norm()).item()
    q = copy.copy(chat)
    q.model = model
    score = run_task(q, "ifeval-mini", n=12 if SMOKE else 60)["scores"]["ifeval_mini"]
    print(f"{mode:>5}: {model_bytes(model) / 2**20:5.2f} MB, logits drift {drift:.4f}, "
          f"instruction following {score:.0%}")

# %% [markdown]
# ## 7. The server
#
# The server speaks the protocol in `contracts/serving-api.md`:
#
# - `GET /` serves the demo page; `GET /health` reports the model, quantization and device.
# - `POST /v1/chat` answers one request, optionally with speech, as one response.
# - The WebSocket `/v1/realtime` streams a conversation: microphone audio and text in; `vad`,
#   `text.delta`, binary `audio.delta` and `turn.done` messages out.
#
# Two things need care. First, **barge-in**: the user may talk over the answer. So the answer is
# made in a worker thread while the connection keeps listening. An `interrupt` message, or speech
# heard by Chapter 18's voice detector, sets a flag that stops the answer within one audio chunk. Second, *pacing*: audio goes out at playback speed, so that an interrupt still finds
# audio to stop. Helpers first. They start `omni/infer/server.py`.

# %% tags=["export=omni/infer/server.py"]
import asyncio
import base64
import io
import json
import threading
import time
import wave

import numpy as np
import torch

from omni.audio.vad import EnergyVAD, frame_db
from omni.core.device import DEVICE
from omni.core.paths import REPO_ROOT
from omni.infer.streaming import stream_turn

STATIC = REPO_ROOT / "omni" / "infer" / "static"
VOICES = ("tone",)  # built-in synthetic voices only: there is no way to upload one


def pcm16(samples):
    """Float samples in [-1, 1] -> little-endian 16-bit PCM bytes."""
    return (np.clip(np.asarray(samples), -1, 1) * 32767).astype("<i2").tobytes()


def from_pcm16(data):
    """16-bit PCM bytes -> float samples."""
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32767


def wav_base64(samples, rate):
    """Float samples -> a base64 WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm16(samples))
    return base64.b64encode(buffer.getvalue()).decode()

# %% [markdown]
# A `Turn` runs one answer in a worker thread and hands its events to the connection through a
# queue. Its `stop` flag is what an interrupt sets.

# %% tags=["export=omni/infer/server.py"]


class Turn:
    """One answer, made in a worker thread; events arrive on an asyncio queue."""

    def __init__(self, loop, model, tok, prompt, speak, chat, max_new_tokens=32, max_frames=200):
        self.queue, self.stop = asyncio.Queue(), threading.Event()
        self.interrupted_at = None

        def work():
            """Run stream_turn and pass each event to the event loop."""
            for event in stream_turn(model, tok, prompt, speak, max_new_tokens, chat,
                                     stop=self.stop.is_set, max_frames=max_frames):
                loop.call_soon_threadsafe(self.queue.put_nowait, event)
            loop.call_soon_threadsafe(self.queue.put_nowait, None)

        threading.Thread(target=work, daemon=True).start()

    def interrupt(self, clock=time.perf_counter):
        """Ask the answer to stop; remember when."""
        if not self.stop.is_set():
            self.interrupted_at = clock()
            self.stop.set()

# %% [markdown]
# `create_app` builds the application. The model's kind decides what it can do: only a speech-out
# model speaks, and the Thinker of a fine-tuned model reads the chat template.

# %% tags=["export=omni/infer/server.py"]


def create_app(model, tok, kind, run_id="model", quant="none", device=DEVICE, pace=1.0,
               clock=time.perf_counter, max_frames=200):
    """The FastAPI app: GET / and /health, POST /v1/chat, WebSocket /v1/realtime."""
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse

    app = FastAPI(title="omni serve")
    speaks, chat, rate = kind == "speech-out", kind in ("chat", "speech-out"), 16000

    @app.get("/")
    def page():
        """The demo page."""
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        """Model, quantization and device."""
        return {"status": "ok", "model": run_id, "quant": quant, "device": device, "kind": kind,
                "speaks": speaks}

    app.post("/v1/chat")(chat_endpoint(model, tok, kind, speaks, chat, rate, clock, max_frames))
    app.add_api_websocket_route("/v1/realtime", realtime_handler(
        model, tok, speaks, chat, rate, pace, clock, max_frames, WebSocket, WebSocketDisconnect))
    return app

# %% [markdown]
# The chat endpoint runs a whole turn and returns its text, its audio as a sound file, and timings.

# %% tags=["export=omni/infer/server.py"]


def chat_endpoint(model, tok, kind, speaks, chat, rate, clock, max_frames):
    """The handler of POST /v1/chat."""
    from fastapi import HTTPException

    def chat_once(request: dict):
        """One non-streaming answer to the last user message."""
        parts = request["messages"][-1]["content"]
        parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts
        if any(p["type"] != "text" for p in parts):
            raise HTTPException(400, f"this {kind} model takes text only; see Chapter 23")
        text = " ".join(p["text"] for p in parts)
        start = clock()
        events = list(stream_turn(model, tok, text, speaks and request.get("speak", False),
                                  request.get("max_tokens", 32), chat, max_frames=max_frames))
        answer = "".join(d for k, d in events if k == "text.delta")
        audio = [d for k, d in events if k == "audio.delta"]
        return {"text": answer, "audio": wav_base64(np.concatenate(audio), rate) if audio else None,
                "sample_rate": rate, "usage": {"completion_tokens": len(tok.encode(answer))},
                "latency_ms": {**events[-1][1]["latency_ms"], "total": 1000 * (clock() - start)}}

    return chat_once

# %% [markdown]
# The realtime endpoint keeps one loop that receives messages, and one task per answer that sends
# its events. Audio is sent at playback speed (`pace` = 1); after an interrupt, the sender drops
# everything still queued, and `turn.done` reports how many milliseconds stopping took.

# %% tags=["export=omni/infer/server.py"]


def send_turn(ws, turn, rate, pace, clock):
    """A coroutine that sends one answer's events, paced, and drops them after an interrupt."""

    async def send():
        """Send text and audio until the answer ends, then turn.done."""
        chunks = 0
        while (event := await turn.queue.get()) is not None:
            kind, data = event
            if kind == "turn.done":
                stopped = turn.interrupted_at and 1000 * (clock() - turn.interrupted_at)
                cut = data["interrupted"] or turn.stop.is_set()  # cut while it was still playing
                await ws.send_json({"type": "turn.done", **data, "interrupted": cut,
                                    "stopped_after_ms": stopped, "audio_chunks": chunks})
            elif turn.stop.is_set():
                continue  # interrupted: nothing more reaches the speaker
            elif kind == "text.delta":
                await ws.send_json({"type": "text.delta", "text": data})
            else:
                await ws.send_bytes(pcm16(data))
                chunks += 1
                await asyncio.sleep(len(data) / rate * pace)  # playback speed

    return send()

# %% [markdown]
# A `Conversation` holds one connection's state. Audio from the microphone goes through Chapter
# 18's energy detector, 20 ms at a time; speech that starts while an answer plays is a barge-in.
# This model reads text, not speech, so when the user stops talking without having typed, the
# server says so.

# %% tags=["export=omni/infer/server.py"]


class Conversation:
    """One realtime connection: what was typed, the answer playing, and the voice detector."""

    def __init__(self, ws, model, tok, speaks, chat, rate, pace, clock, max_frames=200):
        self.ws, self.model, self.tok, self.speaks, self.chat = ws, model, tok, speaks, chat
        self.rate, self.pace, self.clock, self.max_frames = rate, pace, clock, max_frames
        self.speak, self.text, self.turn, self.vad = False, "", None, EnergyVAD()

    def interrupt(self):
        """Stop the answer that is playing, if any."""
        if self.turn:
            self.turn.interrupt(self.clock)

    async def start_turn(self):
        """Answer the typed text, interrupting any answer still playing."""
        self.interrupt()
        prompt, self.text = self.text.strip(), ""
        if not prompt:
            await self.ws.send_json({"type": "error", "code": "empty", "message": "nothing typed"})
            return
        self.turn = Turn(asyncio.get_running_loop(), self.model, self.tok, prompt, self.speak,
                         self.chat, max_frames=self.max_frames)
        asyncio.ensure_future(send_turn(self.ws, self.turn, self.rate, self.pace, self.clock))

    async def on_audio(self, data):
        """Feed microphone audio (16-bit PCM, 16 kHz) to the voice detector."""
        for db in frame_db(torch.as_tensor(from_pcm16(data)), 16000, 20).tolist():
            event = self.vad.update(db)
            if event == "start":
                await self.ws.send_json({"type": "vad", "state": "speech_start"})
                self.interrupt()  # barge-in
            elif event == "end":
                await self.ws.send_json({"type": "vad", "state": "speech_end"})
                if self.text.strip():
                    await self.start_turn()
                else:
                    await self.ws.send_json({"type": "error", "code": "no_asr",
                                             "message": "this model reads text: please type"})

# %% [markdown]
# `on_message` handles the protocol's text messages; `realtime_handler` wires a connection to
# a `Conversation`.

# %% tags=["export=omni/infer/server.py"]


async def on_message(self, data):
    """Handle one JSON message from the client."""
    if data["type"] == "session.start":
        if data.get("voice", "tone") not in VOICES:
            await self.ws.send_json({"type": "error", "code": "voice",
                                     "message": f"built-in voices only: {', '.join(VOICES)}"})
        self.speak = self.speaks and data.get("speak", False)
    elif data["type"] == "input.text":
        self.text += data["text"]
    elif data["type"] == "input.end":
        await self.start_turn()
    elif data["type"] == "interrupt":
        self.interrupt()
    elif data["type"] == "input.image":
        await self.ws.send_json({"type": "error", "code": "image",
                                 "message": "this server's models read text only"})


Conversation.on_message = on_message

# %% [markdown]
# The endpoint itself: accept the connection, then pass binary audio and text messages to the
# conversation until the client leaves.

# %% tags=["export=omni/infer/server.py"]


def realtime_handler(model, tok, speaks, chat, rate, pace, clock, max_frames, WebSocket,
                     Disconnect):
    """The /v1/realtime endpoint: listen, detect speech, answer, and stop on barge-in."""

    async def realtime(ws: WebSocket):
        """One conversation over a WebSocket."""
        await ws.accept()
        talk = Conversation(ws, model, tok, speaks, chat, rate, pace, clock, max_frames)
        try:
            while (message := await ws.receive())["type"] != "websocket.disconnect":
                if message.get("bytes") is not None:
                    await talk.on_audio(message["bytes"])
                else:
                    await talk.on_message(json.loads(message["text"]))
        except Disconnect:
            pass
        talk.interrupt()

    return realtime

# %% [markdown]
# ## 8. Try the server
#
# FastAPI's test client runs the app in-process, so we can talk to it without opening a port. Ask
# `/health`, send one chat request, then open a realtime session and interrupt an answer.

# %%
try:
    from fastapi.testclient import TestClient
except ImportError:  # the server needs the serve group: uv sync --group serve
    TestClient = None
if TestClient:
    from omni.infer.server import create_app

    client = TestClient(create_app(chat.model, chat.tok, "chat", run_id="ch11-sft-smoke"))
    print(client.get("/health").json())
    reply = client.post("/v1/chat", json={"messages": [{"role": "user", "content":
                                                         "Say moon three times."}]}).json()
    print("chat:", repr(reply["text"]), reply["latency_ms"])
    with client.websocket_connect("/v1/realtime") as ws:
        ws.send_json({"type": "session.start", "speak": False, "voice": "tone"})
        ws.send_json({"type": "input.text", "text": "Reverse these words: cat dog sun"})
        ws.send_json({"type": "input.end"})
        messages = []
        while not messages or messages[-1]["type"] != "turn.done":
            messages.append(ws.receive_json())
    print("realtime:", [m["type"] for m in messages], messages[-1]["latency_ms"])

# %% [markdown]
# To use the demo page, start the server and open the address it prints in a browser:
#
# ```bash
# uv sync --group serve
# omni serve --ckpt runs/ch17-smoke/checkpoints/last           # speaks with the tone voice
# omni serve --ckpt runs/ch11-sft-smoke/checkpoints/last --quant int8
# ```
#
# On a laptop, everything runs on the CPU, or on Apple's GPU through PyTorch's `mps` device.
# Quantization matters most there: memory, not arithmetic, limits the speed (bonus 02).

# %% [markdown]
# ## 9. Quantize from the command line
#
# `omni quantize` writes a quantized copy of a checkpoint that `omni eval` and `omni serve` load
# like any other. The function below quantizes a checkpoint in memory and reports size, speed and
# the change in its instruction-following score. It goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Quantize a text or chat checkpoint to int8 and int4; report size, speed and score."""
    import argparse
    import copy

    from omni.eval.harness import load_bundle, run_task
    from omni.eval.latency import generation_latency
    from omni.infer.quant import model_bytes, quantize_model

    parser = argparse.ArgumentParser(description="Chapter 23: quantization")
    parser.add_argument("--ckpt", required=True, help="a text or chat checkpoint folder")
    parser.add_argument("--group", type=int, default=64, help="int4 group size")
    parser.add_argument("--n", type=int, default=60, help="instruction-following items")
    args = parser.parse_args(argv)
    bundle = load_bundle(args.ckpt)
    task = "ifeval-mini" if bundle.kind == "chat" else "core-mini"
    for mode in ("none", "int8", "int4"):
        q = copy.copy(bundle)
        if mode != "none":
            q.model = quantize_model(copy.deepcopy(bundle.model), mode, args.group)
        speed = generation_latency(q.model, list(range(1, 17)), new_tokens=16)["tokens_per_s"]
        score = next(iter(run_task(q, task, n=args.n)["scores"].values()))
        print(f"{mode:>5}: {model_bytes(q.model) / 2**20:5.2f} MB, {speed:6.0f} tokens/s, "
              f"{task} {score:.0%}")

# %% [markdown]
# Run it here on the fine-tuned model.

# %%
main(["--ckpt", str(CHAT), "--n", "12" if SMOKE else "60"])

# %% [markdown]
# **Expected output** (Chapter 11's smoke model; speeds vary)
#
# ```text
#  none:  2.37 MB,   1500 tokens/s, ifeval-mini 88%
#  int8:  1.34 MB,   1100 tokens/s, ifeval-mini 88%
#  int4:  1.07 MB,    900 tokens/s, ifeval-mini 85%
# ```
#
# Quantized layers are smaller but slower here: rebuilding floats in Python costs more than it
# saves on a tiny model. Real kernels unpack inside the matrix product, so large models get faster.

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Batched answers differ from single ones | Padding not masked, or right padding with learned positions | Left-pad, mask padding keys, use rotary positions |
# | The first audio comes late | Audio waits for the whole text, or for the whole speech | Stream every frame; let the Talker start early (Qwen2.5-Omni) |
# | Interrupt takes seconds | Audio was all sent at once, or generation blocks the connection | Pace audio to playback; generate in a worker; check a stop flag |
# | int4 model talks nonsense | Outlier weights blow up the group scales | Smaller groups; keep sensitive layers in 8 or 16 bits; GPTQ or AWQ |
# | Speculative decoding is slower | The draft guesses rarely, or costs too much | A distilled draft (exercise 3); fewer guesses per round |
# | The server is reachable from the network | Bound to 0.0.0.0 | Bind to 127.0.0.1; put real servers behind authentication |

# %% [markdown]
# ## Scale-up path
#
# - **A serving engine:** vLLM or SGLang add continuous batching, paged key-value memory and fused
#   quantized kernels; vLLM-Omni serves Thinker–Talker models (bonus 01, practitioner path).
# - **Better 4-bit:** GPTQ and AWQ pick roundings that protect the most important weights; the
#   same `QuantLinear` layout stores their output.
# - **Latency:** start the Talker after the Thinker's first few tokens, and decode audio in chunks of
#   one frame, to get first audio well under a second on a 24 GB GPU (the capstone's target).

# %% [markdown]
# ## Recap
#
# - Batched decoding left-pads prompts and masks padding; rotary positions make the shift harmless.
# - Streaming sends text and audio as events, so the first sound comes early.
# - Speculative decoding checks a draft's guesses in one pass and keeps the target's exact output.
# - Weight-only int8 costs almost nothing in quality; int4 halves the size again, with some loss.
# - A local server must pace audio, stop on barge-in, and bind to your own computer only.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** measure tokens per second against batch size.
# 2. **Core:** write a key-value cache eviction policy that keeps the first and the most recent
#    tokens.
# 3. **Stretch:** write the loss that trains a draft model to imitate the target.
#
# ## Further reading
#
# - [Serving and inference](../../docs/resources.md#12-serving-and-inference): vLLM, SGLang,
#   llama.cpp and the techniques behind them.
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): how
#   Qwen-Omni and Moshi keep speech latency low.
# - [Evaluation](../../docs/resources.md#11-evaluation): measuring quality after quantization.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
