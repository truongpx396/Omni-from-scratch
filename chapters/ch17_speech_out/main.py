# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 17: Speaking — streaming speech output
#
# **In one sentence:** you will add a "Talker" that turns the language model's thoughts into codec
# tokens, frame by frame, so speech starts playing before the answer is finished.
#
# **Everyday analogy:** a simultaneous interpreter does not wait for the end of a speech. They
# start talking a moment after the speaker, and keep pace.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Question] --> B[Thinker: language model]
#     B --> C[Answer text]
#     B --> D[Hidden states]
#     D --> E[Talker]
#     E --> F[Codec frames, delay pattern]
#     F --> G[Codec decoder]
#     G --> H[Speech, streamed]
#     classDef media fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A media
#     class B,D,E,G model
#     class C,F,H out
# ```
#
# Qwen-Omni and MiniCPM-o split speaking in two. The **Thinker** is the language model: it reads
# the question and writes the answer. The **Talker** is a smaller model that reads the Thinker's
# hidden states and writes **codec tokens** (Chapter 16). A codec decoder turns them into sound.
# Because the Talker writes one frame at a time, audio can play as soon as the first frames exist.

# %% [markdown]
# > ⚠️ **Responsible use:** speech generation can be misused to impersonate people. This chapter
# > uses only built-in synthetic voices; never train or prompt a speech model to imitate a real
# > person's voice without their explicit consent, and label generated speech as generated.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | lay out codec frames with the delay pattern, build a Talker conditioned on Thinker hidden states, stream speech frame by frame, and measure time to first audio |
# | **You need** | Chapter 16 (the codec) and Chapter 06 (the modern model) |
# | **Reading time** | about 75 minutes |
# | **Compute** | about 3 minutes on a laptop CPU. Full run: about 8 hours on one 24 GB GPU. |
# | **Tracks** | required for every track except the practitioner fast path |

# %% [markdown]
# ## Setup
#
# The Talker writes codes of Chapter 16's codec. We load the codec that Chapter 16 trained, or train
# a small one now if it is missing (about a minute).

# %%
import os
import time
from pathlib import Path

import torch

from omni.core.checkpoint import find_checkpoint, load_checkpoint
from omni.core.config import load_config
from omni.tokenizers.codec_scratch import SpeechCodec, train_codec

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
codec_cfg = load_config("../ch16_tokenizers_vq_codec/configs/smoke.toml",
                        ["run.out_dir=../../runs"])
saved = find_checkpoint("../../runs/ch16-codec-smoke/checkpoints/last")
if saved:
    c = codec_cfg.codec
    codec = SpeechCodec(c.width, c.dim, c.n_codebooks, c.codebook_size, tuple(c.strides))
    load_checkpoint(saved, codec, restore_rng=False)
else:
    if SMOKE:  # a quick, weak codec, saved apart from the real one
        codec_cfg.train.max_steps = codec_cfg.eval.every_steps = 10
        codec_cfg.run.name = "ch16-codec-quick"
    codec = train_codec(codec_cfg)[0]
codec.eval()
print(f"codec: {codec.frame_rate} frames per second, {len(codec.rvq.layers)} codebooks")

# %% [markdown]
# ## 1. A built-in synthetic voice
#
# A Talker learns from pairs of text and speech. Real systems synthesize speech-instruction data
# with an openly licensed text-to-speech system and its built-in voices. Ours is the simplest
# possible built-in voice: Chapter 14's tone speech, with fixed timing, so the same text always
# sounds the same. Words come from Chapter 14's list of 10 spoken commands. This becomes
# `omni/data/multimodal/synth_speech.py`, which also writes speech-instruction pairs to disk.

# %% tags=["export=omni/data/multimodal/synth_speech.py"]
import json
import random
from pathlib import Path

import numpy as np

from omni.data.multimodal.audio_text import COMMANDS, TONE_HZ

OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left", "on": "off",
            "off": "on", "yes": "no", "no": "yes", "stop": "go", "go": "stop"}


def speak(text, rate=16000, letter=0.1, gap=0.02, word_gap=0.15, hop=1280):
    """The built-in tone voice: each letter a fixed-length tone; the length rounded up to hop."""
    pieces = [np.zeros(int(rate * 0.1))]
    for i, word in enumerate(text.split()):
        pieces += [np.zeros(int(rate * word_gap))] if i else []
        for ch in word:
            t = np.arange(int(rate * letter)) / rate
            fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
            pieces += [0.3 * fade * np.sin(2 * np.pi * TONE_HZ[ch] * t), np.zeros(int(rate * gap))]
    audio = np.concatenate(pieces + [np.zeros(int(rate * 0.1))])
    return np.pad(audio, (0, -len(audio) % hop)).astype(np.float32)


def instruction_pair(rng):
    """A spoken instruction and its answer: an opposite, or a phrase to repeat."""
    if rng.random() < 0.5:
        word = rng.choice(COMMANDS)
        return f"opposite of {word}", OPPOSITE[word]
    phrase = " ".join(rng.choice(COMMANDS) for _ in range(rng.randint(1, 3)))
    return f"repeat {phrase}", phrase

# %% [markdown]
# A small recipe writes speech-instruction pairs to disk: the instruction and the answer as
# Waveform Audio File Format (WAV) files, plus a `pairs.jsonl` index. The bundled samples in `data/samples/audio/spoken_instruct/`
# came from it.

# %% tags=["export=omni/data/multimodal/synth_speech.py"]
def write_wav(path, samples, rate=16000):
    """Write mono 16-bit PCM from floats in [-1, 1]."""
    import wave
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())


def write_pairs(out_dir, count=20, seed=0):
    """Synthesize count instruction-answer pairs with the built-in voice into out_dir."""
    out_dir, rng, lines = Path(out_dir), random.Random(seed), []
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        instruction, answer = instruction_pair(rng)
        for kind, text in (("instruction", instruction), ("answer", answer)):
            write_wav(out_dir / f"{i:02d}_{kind}.wav", speak(text))
        lines.append({"instruction": instruction, "answer": answer, "voice": "builtin-tone",
                      "instruction_audio": f"{i:02d}_instruction.wav",
                      "answer_audio": f"{i:02d}_answer.wav"})
    (out_dir / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), "utf-8")
    return lines

# %% [markdown]
# Speak a phrase and encode it with the codec: a second of speech becomes 12.5 frames, each with
# one code per codebook.

# %%
from omni.data.multimodal.synth_speech import instruction_pair, speak

audio = speak("stop go")
codes = codec.encode(torch.as_tensor(audio)[None], 4)[0]
print(f"'stop go': {len(audio) / 16000:.2f} s -> codes {tuple(codes.shape)} (codebooks, frames)")
print("first frames:", codes[:, :4].tolist())
print("an instruction pair:", instruction_pair(__import__("random").Random(3)))

# %% [markdown]
# **Expected output** (the codes depend on the trained codec)
#
# ```text
# codec: 12.5 frames per second, 8 codebooks
# 'stop go': 1.12 s -> codes (4, 14) (codebooks, frames)
# first frames: [[198, 65, 103, 187], [229, 130, 232, 64], [1, 22, 50, 245], [197, 35, 114, 114]]
# an instruction pair: ('opposite of stop', 'go')
# ```

# %% [markdown]
# ## 2. The delay pattern
#
# Each frame has K codes, one per codebook, and the finer codebooks depend on the coarser ones. A
# model could predict a frame's codes one after another (K steps per frame), or all at once (they
# could not see each other). The **delay pattern** of MusicGen is the middle way: shift codebook k
# right by k steps. At each step the model writes K codes at once, and codebook k's code for frame t
# is written one step after codebook k − 1's, so it can see it.
#
# **By hand:** with 3 codebooks and frames a, b, c (codes a0 a1 a2, …), the steps hold
# `a0 b0 c0 · ·`, `· a1 b1 c1 ·` and `· · a2 b2 c2`, where `·` is padding. Frame a is complete at
# step 3, frame c at step 5. This becomes `omni/audio/delay_pattern.py`.

# %% tags=["export=omni/audio/delay_pattern.py"]
import torch


def build_delay(codes, pad):
    """(..., K, T) codes -> (..., K, T + K - 1): codebook k shifted right by k, gaps set to pad."""
    *batch, K, T = codes.shape
    out = torch.full((*batch, K, T + K - 1), pad, dtype=codes.dtype, device=codes.device)
    for k in range(K):
        out[..., k, k:k + T] = codes[..., k, :]
    return out


def unbuild_delay(delayed):
    """The exact inverse of build_delay: (..., K, S) -> (..., K, S - K + 1)."""
    K, T = delayed.shape[-2], delayed.shape[-1] - delayed.shape[-2] + 1
    return torch.stack([delayed[..., k, k:k + T] for k in range(K)], dim=-2)

# %% [markdown]
# Check the hand example with numbers: frame t, codebook k holds 10 × t + k.

# %%
from omni.audio.delay_pattern import build_delay, unbuild_delay

frames = torch.tensor([[10 * t + k for t in range(3)] for k in range(3)])
delayed = build_delay(frames, pad=-1)
print(delayed.tolist())
print("round trip exact:", torch.equal(unbuild_delay(delayed), frames))

# %% [markdown]
# **Expected output**
#
# ```text
# [[0, 10, 20, -1, -1], [-1, 1, 11, 21, -1], [-1, -1, 2, 12, 22]]
# round trip exact: True
# ```

# %% [markdown]
# ## 3. The Talker
#
# The Talker is a small decoder-only transformer, built from Chapter 06's blocks. Its sequence is:
#
# - first, the Thinker's **hidden states** for the answer text, mapped to the Talker's width. They
#   say what to say. We pad them to a fixed number of tokens (`talker.cond_len`): Chapter 14 showed
#   that padding that varies between training and use quietly breaks generation.
# - then the codec frames, laid out with the delay pattern. Each step's input is the sum of K code
#   embeddings, one table per codebook, and K output heads predict the next step's K codes.
#
# Three extra code values per codebook: *padding*, *start* and *end*. Codebook 0 writes end
# after the last frame; that is how the Talker decides when to stop. This becomes
# `omni/audio/talker.py`.

# %% tags=["export=omni/audio/talker.py"]
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.audio.delay_pattern import build_delay
from omni.core.device import DEVICE
from omni.nn.modern.model import ModernBlock, ModernConfig
from omni.nn.modern.rmsnorm import RMSNorm


class Talker(nn.Module):
    """Writes K codec codes per step, reading the Thinker's hidden states first."""

    def __init__(self, d_thinker, n_codebooks=4, codebook_size=256, d_model=128, n_layers=2,
                 n_heads=4):
        super().__init__()
        self.K, self.V = n_codebooks, codebook_size
        self.pad, self.start, self.end = codebook_size, codebook_size + 1, codebook_size + 2
        self.cond = nn.Linear(d_thinker, d_model)
        self.embed = nn.ModuleList(nn.Embedding(codebook_size + 3, d_model)
                                   for _ in range(n_codebooks))
        c = ModernConfig(vocab_size=1, d_model=d_model, n_layers=n_layers, n_heads=n_heads)
        self.blocks = nn.ModuleList(ModernBlock(c) for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.heads = nn.ModuleList(nn.Linear(d_model, codebook_size + 3)
                                   for _ in range(n_codebooks))

    def forward(self, cond, steps):
        """cond (B, N, d_thinker), steps (B, K, S) -> logits (B, K, S, codebook_size + 3)."""
        x = torch.cat([self.cond(cond),
                       sum(e(steps[:, k]) for k, e in enumerate(self.embed))], dim=1)
        for block in self.blocks:
            x, _, _ = block(x)
        h = self.norm(x[:, cond.shape[1]:])
        return torch.stack([head(h) for head in self.heads], dim=1)

# %% [markdown]
# The targets for one answer: its frames, one closing frame with end on codebook 0, then the delay
# pattern.

# %% tags=["export=omni/audio/talker.py"]
def talker_targets(self, codes):
    """(K, T) codes -> (K, T + K) delayed targets: the frames, then end on codebook 0."""
    closing = torch.full((self.K, 1), self.pad, dtype=codes.dtype)
    closing[0] = self.end
    return build_delay(torch.cat([codes, closing], dim=1), self.pad)


Talker.targets = talker_targets

# %% [markdown]
# The **Thinker–Talker** pair: a frozen language model and the Talker. The Thinker's hidden states
# are the vectors just before its output layer; nothing flows back into the Thinker. Training
# shifts the delayed targets right by one step behind a start step, the same next-step prediction as
# every language model in this course.

# %% tags=["export=omni/audio/talker.py"]
class ThinkerTalker(nn.Module):
    """A frozen Thinker (Chapter 06's model) and a Talker that speaks its answers."""

    def __init__(self, thinker, talker, pad_id, cond_len=16):
        super().__init__()
        self.thinker, self.talker, self.pad_id, self.cond_len = thinker, talker, pad_id, cond_len
        for p in thinker.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def hidden(self, ids):
        """Thinker hidden states (B, cond_len, d) for answer ids, left-padded to cond_len."""
        ids = [[self.pad_id] * (self.cond_len - len(x)) + x[-self.cond_len:] for x in ids]
        ids = torch.tensor(ids, device=next(self.parameters()).device)
        x = self.thinker.tok_emb(ids)
        for block in self.thinker.blocks:
            x, _, _ = block(x)
        return self.thinker.norm(x)

    def forward(self, batch, targets=None):
        """batch {"cond", "steps"} -> (logits, cross-entropy over all K codebooks or None)."""
        logits = self.talker(batch["cond"], batch["steps"])
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 2), targets.flatten(), ignore_index=-100)

# %% [markdown]
# ## 4. Training the Talker
#
# The data: random answers, spoken by the built-in voice and encoded by the codec, which gives the
# target codes. The Thinker reads the answer text and stays frozen. A codec is named in the config
# (`talker.codec`): Chapter 16's from-scratch codec (`scratch:<checkpoint>`) or the reused Mimi.

# %% tags=["export=omni/audio/talker.py"]
class SpokenAnswers:
    """Batches for Chapter 05's loop: ({"cond", "steps"}, delayed targets) for random answers."""

    def __init__(self, model, tok, codec, answers, seed=0):
        self.model, self.tok, self.codec, self.answers = model, tok, codec, answers
        self.rng, self.cache, self.meta = random.Random(seed), {}, {}

    def codes(self, text):
        """The codec's codes (K, T) for text spoken by the built-in voice (cached)."""
        from omni.data.multimodal.synth_speech import speak
        if text not in self.cache:
            hop = round(self.codec.sample_rate / self.codec.frame_rate)
            wav = torch.as_tensor(speak(text, self.codec.sample_rate, hop=hop))[None]
            wav = wav.to(next(self.codec.parameters()).device)  # encode where the codec lives
            with torch.no_grad():
                self.cache[text] = self.codec.encode(wav)[0, :self.model.talker.K].cpu()
        return self.cache[text]

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Random answers (training) or a fixed list (validation)."""
        rng = self.rng if split == "train" else random.Random(10**6)
        texts = [self.answers(rng) for _ in range(batch_size)]
        talker = self.model.talker
        rows = [talker.targets(self.codes(t)) for t in texts]
        width = max(r.shape[1] for r in rows)
        targets = torch.full((batch_size, talker.K, width), -100)
        steps = torch.full((batch_size, talker.K, width), talker.pad)
        for i, row in enumerate(rows):
            targets[i, :, :row.shape[1]] = row
            steps[i, :, 0], steps[i, :, 1:row.shape[1]] = talker.start, row[:, :-1]
        cond = self.model.hidden([self.tok.encode(t) for t in texts])
        return {"cond": cond, "steps": steps.to(device)}, targets.to(device)

# %% [markdown]
# Loading the codec and putting it all together for `omni train talker`. The Thinker starts from
# `train.init_from` when given (Chapter 14's speech-in model in the full run), or from scratch.

# %% tags=["export=omni/audio/talker.py"]
def load_codec(spec, root_cfg):
    """A codec from 'scratch:<checkpoint folder>' (Chapter 16) or 'reused:speech_codec' (Mimi)."""
    from omni.core.checkpoint import load_checkpoint
    from omni.core.config import load_config
    from omni.tokenizers.codec_scratch import SpeechCodec
    if spec == "reused:speech_codec":
        from omni.tokenizers.reused_mimi import load_mimi
        return load_mimi(root_cfg.talker.n_codebooks)
    folder = root_cfg.resolve(spec.removeprefix("scratch:"))
    c = load_config(folder / "config.resolved.toml").codec
    codec = SpeechCodec(c.width, c.dim, c.n_codebooks, c.codebook_size, tuple(c.strides),
                        c.sample_rate)
    load_checkpoint(folder, codec, restore_rng=False)
    return codec.eval()


def codebook_size(codec):
    """Entries per codebook of a scratch codec or of Mimi."""
    return 2048 if not hasattr(codec, "rvq") else len(codec.rvq.layers[0].codebook)

# %% [markdown]
# The training function. It returns everything the rest of the chapter needs.

# %% tags=["export=omni/audio/talker.py"]
def train_talker(cfg, codec=None, resume=None, hooks=None, device=DEVICE):
    """Train a Talker on spoken answers; return (model, tok, codec, data, summary)."""
    import shutil

    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.data.multimodal.synth_speech import instruction_pair
    from omni.nn.modern.model import ModernGPT
    from omni.tokenizers.bpe import BPETokenizer
    from omni.train.loop import train
    from omni.vision.vlm import load_weights, resolve_checkpoint

    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    codec = codec or load_codec(cfg.talker.codec, cfg)
    answer = lambda rng: instruction_pair(rng)[1]  # noqa: E731
    if cfg.train.init_from:
        folder = resolve_checkpoint(cfg.train.init_from)
        tok = BPETokenizer.load(folder / "tokenizer.json")
    else:
        tok = BPETokenizer.train("\n".join(answer(random.Random(i)) for i in range(3000)),
                                 cfg.model.vocab_size)
    tok.save(run_dir / "tokenizer.json")
    cfg.model.vocab_size = tok.vocab_size
    thinker = ModernGPT(ModernConfig.from_config(cfg))
    if cfg.train.init_from:  # a language model, or the language model inside a speech-in model
        from safetensors import safe_open
        with safe_open(str(folder / "model.safetensors"), "pt") as f:
            prefix = "lm." if any(k.startswith("lm.") for k in f.keys()) else ""
        load_weights(thinker, folder, prefix)
    t = cfg.talker
    talker = Talker(cfg.model.d_model, t.n_codebooks, codebook_size(codec), t.d_model,
                    t.n_layers, t.n_heads)
    model = ThinkerTalker(thinker, talker, tok.special["<|pad|>"], t.cond_len)
    data = SpokenAnswers(model, tok, codec, answer, cfg.run.seed)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, codec, data, summary

# %% [markdown]
# Train a Talker for a few hundred steps. The Thinker here is new and stays frozen: its hidden
# states still differ for every answer, which is all the Talker needs to learn to speak them.

# %%
from omni.audio.talker import train_talker

cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs"])
if SMOKE:  # a quick run saves apart from the real one
    cfg.train.max_steps, cfg.eval.every_steps, cfg.run.name = 20, 20, "ch17-quick"
start = time.perf_counter()
model, tok, codec, data, result = train_talker(cfg, codec=codec)
print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f} "
      f"in {time.perf_counter() - start:.0f} s")

# %% [markdown]
# **Expected output** (times vary)
#
# ```text
# step    100 | loss 0.1563 | lr 0.002904
# ...
# step    600 | loss 0.004228 | lr 0.0003 | val_loss 0.005214
# loss 5.71 -> 0.004 in 19 s
# ```

# %% [markdown]
# ## 5. Streaming: speak while writing
#
# Generation follows the delay pattern. At each step the Talker writes K codes; frame t is complete
# K − 1 steps after its first code, and can be decoded and played at once. When codebook 0 writes
# *end*, the other codebooks still need K − 1 steps to finish the last frame. The model never
# chooses padding or start codes: positions that the pattern fixes as padding are set directly, and
# only codebook 0 may write end. This becomes
# `omni/audio/streaming.py`.

# %% tags=["export=omni/audio/streaming.py"]
import torch

from omni.audio.delay_pattern import unbuild_delay


def pick(logits, temperature=0.0, generator=None):
    """One code per row of logits: the best (temperature 0) or a sample."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    if generator is not None and generator.device != probs.device:  # a seeded CPU generator
        return torch.multinomial(probs.to(generator.device), 1, generator=generator)[:, 0].to(
            probs.device)
    return torch.multinomial(probs, 1, generator=generator)[:, 0]


@torch.no_grad()
def talker_steps(model, ids, max_frames=200, temperature=0.0, generator=None):
    """Yield (step, the K codes written at that step, end frame or None) until the speech ends."""
    talker = model.talker
    K = talker.K
    cond = model.hidden([ids])
    steps, end = torch.full((1, K, 1), talker.start, device=cond.device), None
    allowed = torch.zeros(K, talker.V + 3, device=cond.device)
    allowed[:, talker.pad] = allowed[:, talker.start] = float("-inf")  # the pattern places these
    allowed[1:, talker.end] = float("-inf")  # only codebook 0 may end the speech
    for s in range(max_frames + K - 1):
        codes = pick(talker(cond, steps)[0, :, -1] + allowed, temperature, generator)
        if end is None and s >= 0 and codes[0] == talker.end:
            end = s  # frames 0 .. s-1 are the speech
        for k in range(K):  # padding wherever the pattern says so
            if s < k or (end is not None and s >= end + k and not (k == 0 and s == end)):
                codes[k] = talker.pad
        steps = torch.cat([steps, codes.view(1, K, 1)], dim=2)
        yield s, codes, end
        if end is not None and s >= end + K - 2:
            return

# %% [markdown]
# Two ways to use the steps. **Streaming** yields each frame the moment it is complete. *Offline*
# collects every step first and undoes the delay pattern at the end. Both see the same steps, so
# they give the same frames; the tests check it.

# %% tags=["export=omni/audio/streaming.py"]
def stream_frames(model, ids, max_frames=200, temperature=0.0, generator=None):
    """Yield complete frames (K,) one at a time, as soon as each one is finished."""
    K, columns = model.talker.K, []
    for s, codes, end in talker_steps(model, ids, max_frames, temperature, generator):
        columns.append(codes)
        t = s - (K - 1)  # frame t got its last code at this step
        if t >= 0 and (end is None or t < end):
            yield torch.stack([columns[t + k][k] for k in range(K)])


def generate_offline(model, ids, max_frames=200, temperature=0.0, generator=None):
    """All frames at once (K, T): collect every step, then undo the delay pattern."""
    columns, end = [], None
    for _, codes, step_end in talker_steps(model, ids, max_frames, temperature, generator):
        columns.append(codes)
        end = step_end
    grid = torch.stack(columns, dim=1)
    frames = unbuild_delay(grid) if grid.shape[1] >= model.talker.K else grid[:, :0]
    return frames[:, :end] if end is not None else frames


def stream_audio(model, codec, ids, chunk_frames=2, **kwargs):
    """Yield waveform chunks: every chunk_frames frames, decode and send what is new."""
    frames, sent = [], 0

    def decoded():
        """The waveform of all frames so far, on the CPU (it goes to a speaker or a file)."""
        device = next(codec.parameters()).device
        with torch.no_grad():
            return codec.decode(torch.stack(frames, dim=1)[None].to(device))[0].cpu()

    for frame in stream_frames(model, ids, **kwargs):
        frames.append(frame)
        if len(frames) % chunk_frames == 0:
            wav = decoded()
            yield wav[sent:]
            sent = len(wav)
    if frames and len(frames) % chunk_frames:
        yield decoded()[sent:]

# %% [markdown]
# **Time to first audio** is what a listener feels: how long after the question the first sound
# plays. A small meter records it while a stream runs. Its clock can be swapped for a fake one, so
# tests can check it exactly. This becomes `omni/audio/latency.py`.

# %% tags=["export=omni/audio/latency.py"]
import time


class LatencyMeter:
    """Milliseconds to the first chunk and to the end of a stream; the clock can be replaced."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock

    def measure(self, chunks):
        """Run the stream; return {"first_audio_ms", "total_ms", "chunks"}."""
        start, first, out = self.clock(), None, []
        for chunk in chunks:
            if first is None:
                first = self.clock()
            out.append(chunk)
        end = self.clock()
        first = end if first is None else first
        return {"first_audio_ms": (first - start) * 1000, "total_ms": (end - start) * 1000,
                "chunks": out}

# %% [markdown]
# Score the Talker on answers it never saw: does it write exactly the codec frames of the built-in
# voice? Then stream one answer, measure its first audio, and save it as a WAV file to listen to.

# %% tags=["export=omni/audio/talker.py"]
def speech_accuracy(model, tok, data, texts):
    """(share of answers spoken frame-exact, share of codes right) for texts, greedy decoding."""
    from omni.audio.streaming import generate_offline
    exact, right, total = 0, 0, 0
    for text in texts:
        want, got = data.codes(text), generate_offline(model, tok.encode(text)).cpu()
        n = min(want.shape[1], got.shape[1])
        exact += int(want.shape == got.shape and torch.equal(want, got))
        right += int((want[:, :n] == got[:, :n]).sum())
        total += want.numel()
    return exact / len(texts), right / total

# %% [markdown]
# Run both on 20 held-out answers.

# %%
import random

import numpy as np

from omni.audio.latency import LatencyMeter
from omni.audio.streaming import stream_audio
from omni.audio.talker import speech_accuracy
from omni.data.multimodal.synth_speech import write_wav

held_out = [instruction_pair(random.Random(10**7 + i))[1] for i in range(20)]
exact, codes_right = speech_accuracy(model, tok, data, held_out)
print(f"held-out answers spoken frame-exact: {exact:.0%}; codes right: {codes_right:.1%}")
text = held_out[1]
report = LatencyMeter().measure(stream_audio(model, codec, tok.encode(text)))
audio = np.concatenate([c.numpy() for c in report["chunks"]])
write_wav(Path("../../runs") / "ch17_answer.wav", audio)
print(f"{text!r}: first audio after {report['first_audio_ms']:.0f} ms; {len(audio) / 16000:.2f} s "
      f"of speech (the voice: {len(speak(text)) / 16000:.2f} s) in {report['total_ms']:.0f} ms")

# %% [markdown]
# **Expected output** (times vary)
#
# ```text
# held-out answers spoken frame-exact: 95%; codes right: 95.6%
# 'off': first audio after 9 ms; 0.56 s of speech (the voice: 0.56 s) in 22 ms
# ```
#
# 19 of 20 answers the Talker never saw come out frame for frame as the built-in voice says them.
# The first sound is ready after a few milliseconds, while the rest is still being written. Listen
# to `runs/ch17_answer.wav`: it sounds like Chapter 16's codec, because the Talker writes that
# codec's codes. A real voice needs real speech data and the full codec.

# %% [markdown]
# ## 6. The stage, speaking in chat, and the whole chapter
#
# `omni train talker` trains the Talker with the Thinker frozen; it becomes
# `omni/train/stages/talker.py`. `omni chat --ckpt <talker checkpoint> --speak` makes the Thinker
# answer, the Talker speak it, writes each answer to a WAV file (and plays it when `sounddevice` is
# installed), and prints the time to first audio.

# %% tags=["export=omni/train/stages/talker.py"]
from omni.audio.talker import train_talker
from omni.core.device import DEVICE


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a Talker that speaks the frozen Thinker's answers in codec frames."""
    return train_talker(cfg, resume=resume, hooks=hooks, device=device)[4]

# %% [markdown]
# The function below trains a Talker from a config and reports its held-out accuracy and time to
# first audio. It goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Train a Talker from a config; report held-out accuracy and time to first audio."""
    import argparse
    import random

    from omni.audio.latency import LatencyMeter
    from omni.audio.streaming import stream_audio
    from omni.audio.talker import speech_accuracy, train_talker
    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.data.multimodal.synth_speech import instruction_pair

    parser = argparse.ArgumentParser(description="Chapter 17: speaking")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, tok, codec, data, result = train_talker(cfg, resume=resolve_resume(args.resume, cfg),
                                                  device=args.device)
    texts = [instruction_pair(random.Random(10**7 + i))[1] for i in range(20)]
    exact, codes_right = speech_accuracy(model, tok, data, texts)
    latency = LatencyMeter().measure(stream_audio(model, codec, tok.encode(texts[0])))
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f}; held-out answers "
          f"frame-exact {exact:.0%}, codes right {codes_right:.1%}; "
          f"first audio {latency['first_audio_ms']:.0f} ms")

# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch17-summary",
      f"train.max_steps={10 if SMOKE else 200}", "eval.every_steps=1000"])

# %% [markdown]
# **Expected output** (200 steps; the smoke config's 600 reach 95%)
#
# ```text
# loss 5.70 -> 0.113; held-out answers frame-exact 5%, codes right 10.3%; first audio 4 ms
# ```
#
# A loss of 0.11 sounds low, but it is an average over many easy padding positions. Free-running
# speech needs every code right in a row: one early mistake throws off the rest.

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Low training loss, but generated speech goes wrong | The conditioning or audio is padded differently in training and in use | Pad to a fixed length in both (`talker.cond_len`) |
# | The last word is cut off | Generation stopped when codebook 0 wrote end | Run K − 1 more steps so every codebook finishes the last frame |
# | Speech never stops | End was never learned, or sampling skips it | Add the end code to every target; cap the number of frames |
# | The first audio arrives late | Decoding waits for too many frames, or the Thinker writes the whole answer first | Decode every 1 to 2 frames; let the Talker start on the Thinker's first tokens |
# | Clicks between chunks | Each chunk is decoded without context | Decode with overlap, or use a codec with causal convolutions (Mimi streams) |

# %% [markdown]
# ## Scale-up path
#
# - **A real voice:** synthesize spoken answers with an openly licensed text-to-speech system and
#   its built-in voices (`synth_speech.write_pairs` with a real voice), and use the reused Mimi
#   codec (`talker.codec = "reused:speech_codec"`).
# - **A real Thinker:** start from Chapter 14's speech-in model (`train.init_from =
#   "artifact:ch14/speech-in"`): spoken question in, spoken answer out (`configs/full.toml`).
# - **Lower latency:** let the Talker start after the Thinker's first few tokens instead of the
#   whole answer, as Qwen2.5-Omni does; bonus 01 covers the depth-transformer variant.

# %% [markdown]
# ## Recap
#
# - A Thinker writes the answer; a Talker reads its hidden states and writes codec frames.
# - The delay pattern shifts codebook k by k steps, so K codes per step can still depend on each
#   other.
# - Codebook 0 writes an end code; generation then finishes the other codebooks.
# - Streaming decodes each frame as soon as it is complete, so audio starts early.
# - Time to first audio is the latency a listener feels; measure it on every change.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** draw the delay pattern for a few frames, and count its steps.
# 2. **Core:** add a speaking-rate control token to the built-in voice and the Talker's input.
# 3. **Stretch:** write the depth-transformer layout, where each frame's codes are predicted one
#    after another by a small second model.
#
# ## Further reading
#
# - [Speech language models](../../docs/resources.md#7-modality-components): Moshi, Mimi, Qwen-Omni
#   Talker, and other speech-generation designs.
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures):
#   Thinker–Talker architectures in detail.
# - [Serving and inference](../../docs/resources.md#12-serving-and-inference): streaming audio to
#   users.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
