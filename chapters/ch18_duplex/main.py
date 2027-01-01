# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 18: Full-duplex conversation
#
# **In one sentence:** you will build a voice assistant that takes turns properly, and then one that
# listens while it speaks, so it can answer quickly and stop the moment you interrupt.
#
# **Everyday analogy:** a walkie-talkie lets only one person talk at a time. A phone call lets both
# talk at once, so you can cut in, and the other person hears you and stops.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     subgraph Half duplex
#     A[Microphone] --> B[Voice activity detection]
#     B --> C[Turn-taking states]
#     C --> D[Answer, or stop on barge-in]
#     end
#     subgraph Full duplex
#     E[User stream] --> G[One model, every 80 ms]
#     F[Own stream and inner text] --> G
#     G --> H[Next own frame and text]
#     end
#     classDef media fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,E,F media
#     class B,C,G model
#     class D,H out
# ```
#
# Most voice assistants are **half duplex**: a detector decides when you stopped talking, then the
# model answers. If you speak while it talks, it should stop: that is **barge-in**. A
# **full-duplex** model such as Moshi works differently. Every 80 milliseconds it hears a frame of
# your speech and writes a frame of its own, so listening, speaking and stopping are all one model.

# %% [markdown]
# > ⚠️ **Responsible use:** an assistant that listens all the time hears everything around it. Tell
# > people when a microphone is on, keep audio only as long as needed, and never use these models
# > to imitate a real person's voice. This chapter uses only synthetic voices.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | detect speech by loudness, run a turn-taking state machine with barge-in, generate overlapping dialogues, and train a tiny model that listens and speaks at once |
# | **You need** | Chapter 17 (speaking) and Chapter 16 (the codec) |
# | **Reading time** | about 75 minutes |
# | **Compute** | about 4 minutes on a laptop CPU. Full run: about 12 hours on one 24 GB GPU. |
# | **Tracks** | optional for every track |

# %% [markdown]
# ## Setup
#
# Like Chapter 17, we need Chapter 16's codec: load it, or train a small one now.

# %%
import os
import time
from pathlib import Path

import numpy as np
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
print(f"codec: {codec.frame_rate} frames per second")

# %% [markdown]
# ## 1. When is someone speaking?
#
# **Voice activity detection (VAD)** decides, frame by frame, whether someone is speaking. The
# simplest detector uses loudness. Measure each 20 ms frame in decibels, then add two habits:
#
# - **hysteresis:** start above a higher level, stop below a lower one, so speech near the
#   threshold does not flicker on and off;
# - **minimum length and hangover:** only start after a few loud frames in a row, and only stop
#   after many quiet ones, because speech has short pauses inside words.
#
# Real systems use small neural detectors, such as Silero, for noisy rooms. This becomes
# `omni/audio/vad.py`.

# %% tags=["export=omni/audio/vad.py"]
import torch


def frame_db(wave, rate=16000, frame_ms=20):
    """Loudness of each frame in decibels: 20 log10 of the root mean square."""
    n = int(rate * frame_ms / 1000)
    wave = torch.as_tensor(wave, dtype=torch.float32)
    frames = wave[: len(wave) // n * n].view(-1, n)
    return 20 * torch.log10(frames.pow(2).mean(1).sqrt() + 1e-10)


class EnergyVAD:
    """Speech detection on frame loudness, with hysteresis, a minimum length and a hangover."""

    def __init__(self, start_db=-30.0, stop_db=-40.0, min_speech=3, hangover=10, frame_ms=20):
        self.start_db, self.stop_db, self.frame_ms = start_db, stop_db, frame_ms
        self.min_speech, self.hangover = min_speech, hangover
        self.speaking, self.loud, self.quiet = False, 0, 0

    def update(self, db):
        """Feed one frame's loudness; return 'start', 'end' or None."""
        if not self.speaking:
            self.loud = self.loud + 1 if db > self.start_db else 0
            if self.loud >= self.min_speech:
                self.speaking, self.quiet = True, 0
                return "start"
        else:
            self.quiet = self.quiet + 1 if db < self.stop_db else 0
            if self.quiet >= self.hangover:
                self.speaking, self.loud = False, 0
                return "end"
        return None

# %% [markdown]
# For a whole recording, collect the segments. Each event is known a few frames late, so the start
# and end times are moved back by the minimum length and the hangover.

# %% tags=["export=omni/audio/vad.py"]
def segments(self, wave, rate=16000):
    """(start, end) seconds of the speech in wave, corrected for the detection delay."""
    frame, out, start = self.frame_ms / 1000, [], None
    for i, db in enumerate(frame_db(wave, rate, self.frame_ms).tolist()):
        event = self.update(db)
        if event == "start":
            start = (i - self.min_speech + 1) * frame
        elif event == "end":
            out.append((round(start, 2), round((i - self.hangover + 1) * frame, 2)))
    return out + ([(round(start, 2), round(len(wave) / rate, 2))] if self.speaking else [])


EnergyVAD.segments = segments

# %% [markdown]
# Try it on a real recording from Chapter 14, with half a second of silence before and after.

# %%
from omni.audio.mel import read_wav
from omni.audio.vad import EnergyVAD, frame_db

clip, rate = read_wav("../../data/samples/audio/1272-141231-0013.wav")
padded = torch.cat([torch.zeros(8000), clip, torch.zeros(8000)])
levels = frame_db(padded)
print(f"loudness: quietest {levels.min():.0f} dB, loudest {levels.max():.0f} dB")
print(f"speech from 0.50 to {0.5 + len(clip) / rate:.2f} s; detected:",
      EnergyVAD().segments(padded))

# %% [markdown]
# **Expected output**
#
# ```text
# loudness: quietest -200 dB, loudest -11 dB
# speech from 0.50 to 2.14 s; detected: [(1.1, 1.88)]
# ```
#
# The clip itself starts and ends with quiet breathing room, so the detected speech is shorter than
# the clip: the words "the twenties" run from about 1.1 to 1.9 s. The silence we added reads −200
# dB, which is exact zeros.

# %% [markdown]
# ## 2. Taking turns, and barge-in
#
# A half-duplex assistant is a small **state machine**:
#
# - *listening* until the detector says the user stopped;
# - *thinking* while the model prepares an answer;
# - *speaking* while the answer plays;
# - *interrupted* if the user starts talking during the answer: stop playback at once, then
#   listen again.
#
# How fast is "at once"? The detector needs `min_speech` loud frames (3 × 20 ms) to notice the
# user, plus the frame being measured. That is about 80 ms, well inside the 200 ms that people
# accept. This becomes `omni/audio/turn_taking.py`.

# %% tags=["export=omni/audio/turn_taking.py"]
from omni.audio.vad import frame_db

LISTENING, THINKING, SPEAKING, INTERRUPTED = "listening", "thinking", "speaking", "interrupted"


class TurnTaker:
    """Half-duplex turn-taking with barge-in; records (time, state) at every change."""

    def __init__(self):
        self.state, self.history = LISTENING, [(0.0, LISTENING)]

    def go(self, state, t):
        """Move to state at time t."""
        self.state = state
        self.history.append((round(t, 3), state))

    def on_speech_start(self, t):
        """The user starts talking: interrupt an answer, or keep listening."""
        if self.state == SPEAKING:
            self.go(INTERRUPTED, t)
        elif self.state == THINKING:
            self.go(LISTENING, t)  # the user was not done after all

    def on_speech_end(self, t):
        """The user stopped talking: time to think of an answer."""
        if self.state == LISTENING:
            self.go(THINKING, t)

    def on_reply_ready(self, t):
        """The answer is ready to play."""
        if self.state == THINKING:
            self.go(SPEAKING, t)

    def on_playback_stopped(self, t):
        """Playback finished or was cut: listen again."""
        if self.state in (SPEAKING, INTERRUPTED):
            self.go(LISTENING, t)

# %% [markdown]
# A *simulation* runs the machine on a recording, frame by frame. Time comes from the frame count,
# not from the computer's clock, so the result is exact and repeatable: the same idea as Chapter
# 17's replaceable clock.

# %% tags=["export=omni/audio/turn_taking.py"]
def simulate(user_wave, vad, think_seconds=0.3, reply_seconds=2.0, rate=16000):
    """Run turn-taking over a user recording; return the history and when playback was cut."""
    frame, machine = vad.frame_ms / 1000, TurnTaker()
    ready_at = playing_until = cut_at = None
    for i, db in enumerate(frame_db(user_wave, rate, vad.frame_ms).tolist()):
        t = (i + 1) * frame  # a frame is known once it has fully arrived
        event = vad.update(db)
        if event == "start":
            machine.on_speech_start(t)
            if machine.state == INTERRUPTED:
                cut_at = t
                machine.on_playback_stopped(t)  # stop playback in the same frame
        elif event == "end":
            machine.on_speech_end(t)
            ready_at = t + think_seconds
        if machine.state == THINKING and t >= ready_at:
            machine.on_reply_ready(t)
            playing_until = t + reply_seconds
        if machine.state == SPEAKING and t >= playing_until:
            machine.on_playback_stopped(t)
    return {"history": machine.history, "cut_at": cut_at}

# %% [markdown]
# Simulate a user who says a word, waits while the assistant answers, then cuts in at 1.5 s.

# %%
from omni.audio.turn_taking import simulate
from omni.data.multimodal.synth_speech import speak

user = np.zeros(16000 * 3, dtype=np.float32)
first, second = speak("stop"), speak("go")
user[:len(first)] = first
cut_in = 1.5
user[int(cut_in * 16000):int(cut_in * 16000) + len(second)] = second
speech_starts = cut_in + 0.1  # the voice starts with 0.1 s of silence
result = simulate(user, EnergyVAD(), think_seconds=0.2, reply_seconds=2.0)
for t, state in result["history"]:
    print(f"{t:5.2f} s  {state}")
print(f"playback stopped {1000 * (result['cut_at'] - speech_starts):.0f} ms after the user spoke")

# %% [markdown]
# **Expected output**
#
# ```text
#  0.00 s  listening
#  0.76 s  thinking
#  0.96 s  speaking
#  1.66 s  interrupted
#  1.66 s  listening
#  2.02 s  thinking
#  2.22 s  speaking
# playback stopped 60 ms after the user spoke
# ```
#
# The user's "stop" ends at about 0.56 s; the hangover adds 0.2 s before thinking starts. The
# cut-in is caught after 3 loud frames, 60 ms. Then the machine treats "go" as a new turn.

# %% [markdown]
# ## 3. Full duplex: one model, two streams
#
# The half-duplex machine has fixed delays: the hangover before it answers, and the detector before
# it stops. It also cannot talk and listen at the same time. **Moshi** removes the machine. At every
# step of 80 ms, one model reads:
#
# - the *user's* newest codec frame (what it hears now);
# - its *own* previous codec frame (what it just said, or silence);
# - its own previous **inner-monologue** text token (the word it is saying, written as text).
#
# It writes its own next frame and text token. Silence is just another frame. So deciding when to
# answer and when to stop are learned from data, like everything else. The text stream helps the
# model plan words, the way Chapter 17's Talker reads the Thinker.

# %% [markdown]
# ## 4. Dialogues with overlaps
#
# Full-duplex data needs both sides on separate tracks, with real overlaps. We generate them. The
# user says a command; after a short pause, the model answers with its *opposite* ("up" → "down")
# in the built-in voice, and its text stream holds that word in the frame where it starts. In 40%
# of answers the user cuts in, and the model's track goes silent from that frame; then it answers
# the new word. All speech starts on frame boundaries. This becomes
# `omni/data/multimodal/synth_duplex.py`.

# %% tags=["export=omni/data/multimodal/synth_duplex.py"]
import json
import random
from pathlib import Path

import numpy as np

from omni.data.multimodal.audio_text import COMMANDS
from omni.data.multimodal.synth_speech import OPPOSITE, speak, write_wav

WORDS = list(COMMANDS)  # text tokens 0..9; NO_WORD = 10 means "no new word this frame"
NO_WORD = len(WORDS)


def make_dialogue(seed, frames=75, hop=1280, rate=16000, interrupt=0.4):
    """{"user", "model": waveforms; "text": word id per frame; "turns"; "cut": first cut frame}."""
    rng = random.Random(seed)
    user, model = np.zeros(frames * hop, np.float32), np.zeros(frames * hop, np.float32)
    text, turns, cut = [NO_WORD] * frames, [], None
    f = round(rng.uniform(0.2, 1.0) * rate / hop)
    while f < frames - 10:
        word = rng.choice(WORDS)
        said, reply = speak(word, rate, hop=hop), speak(OPPOSITE[word], rate, hop=hop)
        start = f + len(said) // hop + round(0.3 * rate / hop)  # answer after a 0.3 s pause
        if start + len(reply) // hop > frames:
            break
        user[f * hop:f * hop + len(said)] += said
        text[start] = WORDS.index(OPPOSITE[word])
        turns.append({"user_start": f, "model_start": start, "reply": OPPOSITE[word]})
        stop = start + len(reply) // hop
        if rng.random() < interrupt and stop - start > 3:  # the user cuts in
            stop = start + rng.randint(1, stop - start - 2)
            cut = cut if cut is not None else stop
            f = stop
        else:
            f = stop + round(rng.uniform(0.3, 1.0) * rate / hop)
        model[start * hop:stop * hop] += reply[:(stop - start) * hop]
    return {"user": user, "model": model, "text": text, "turns": turns, "cut": cut}

# %% [markdown]
# A recipe writes dialogues to disk for listening: both tracks as Waveform Audio File Format (WAV)
# files, plus the events. The
# 5 bundled samples in `data/samples/audio/duplex/` came from it.

# %% tags=["export=omni/data/multimodal/synth_duplex.py"]
def write_dialogues(out_dir, count=5, seed=0):
    """Write count dialogues (user and model tracks, and their events) into out_dir."""
    out_dir, lines = Path(out_dir), []
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        d = make_dialogue(seed + i)
        write_wav(out_dir / f"{i}_user.wav", d["user"])
        write_wav(out_dir / f"{i}_model.wav", d["model"])
        lines.append({"user": f"{i}_user.wav", "model": f"{i}_model.wav", "turns": d["turns"],
                      "cut_frame": d["cut"], "frame_rate": 12.5, "voice": "builtin-tone"})
    (out_dir / "dialogues.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), "utf-8")
    return lines

# %% [markdown]
# Look at one dialogue as two rows, one character per frame: `U` where the user speaks, `M` where the
# model speaks, and `|` where the user cut in.

# %%
from omni.data.multimodal.synth_duplex import make_dialogue

dialogue = make_dialogue(4)
def loud(track):
    """For each 80 ms frame: is anything audible?"""
    return [np.abs(track[i * 1280:(i + 1) * 1280]).max() > 0.05 for i in range(75)]



print("user  " + "".join("U" if x else "." for x in loud(dialogue["user"])))
print("model " + "".join("|" if i == dialogue["cut"] else "M" if x else "."
                         for i, x in enumerate(loud(dialogue["model"]))))
print("turns:", [(t["user_start"], t["model_start"], t["reply"]) for t in dialogue["turns"]])

# %% [markdown]
# **Expected output**
#
# ```text
# user  ......UUU......................UUU...........UUUUUU........................
# model ................MMMMM....................MMM|.............MMM..............
# turns: [(5, 15, 'yes'), (30, 40, 'yes'), (44, 57, 'go')]
# ```
#
# The second answer is cut at frame 44, where the user starts the word "stop"; the model then
# answers "go".

# %% [markdown]
# ## 5. A model that listens while it speaks
#
# The model is a small causal transformer over frames, built from Chapter 06's blocks. Each step's
# input is the sum of embeddings: the user's K codes for this frame, the model's own K codes from
# the step before, and its previous text token. Two kinds of heads predict the model's own codes for
# this frame and its text token. Training is next-step prediction on whole dialogues, with both
# tracks encoded by the codec. This becomes `omni/audio/duplex.py`.

# %% tags=["export=omni/audio/duplex.py"]
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.core.device import DEVICE
from omni.data.multimodal.synth_duplex import NO_WORD, WORDS, make_dialogue
from omni.nn.modern.model import ModernBlock, ModernConfig
from omni.nn.modern.rmsnorm import RMSNorm


class DuplexModel(nn.Module):
    """Reads the user's frame, its own last frame and last word; writes its next frame and word."""

    def __init__(self, n_codebooks=2, codebook_size=256, d_model=128, n_layers=3, n_heads=4):
        super().__init__()
        self.K, self.V = n_codebooks, codebook_size
        self.user = nn.ModuleList(nn.Embedding(codebook_size, d_model) for _ in range(n_codebooks))
        self.own = nn.ModuleList(nn.Embedding(codebook_size + 1, d_model)  # + a start code
                                 for _ in range(n_codebooks))
        self.word = nn.Embedding(NO_WORD + 2, d_model)  # + a start token
        c = ModernConfig(vocab_size=1, d_model=d_model, n_layers=n_layers, n_heads=n_heads)
        self.blocks = nn.ModuleList(ModernBlock(c) for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.code_heads = nn.ModuleList(nn.Linear(d_model, codebook_size)
                                        for _ in range(n_codebooks))
        self.word_head = nn.Linear(d_model, NO_WORD + 1)

# %% [markdown]
# The forward pass: sum the three inputs per frame, run the blocks, and score both outputs.

# %% tags=["export=omni/audio/duplex.py"]
def duplex_forward(self, batch, targets=None):
    """batch {"user" (B,K,T), "own" (B,K,T) shifted, "words" (B,T) shifted} -> logits, loss."""
    x = (sum(e(batch["user"][:, k]) for k, e in enumerate(self.user))
         + sum(e(batch["own"][:, k]) for k, e in enumerate(self.own))
         + self.word(batch["words"]))
    for block in self.blocks:
        x, _, _ = block(x)
    h = self.norm(x)
    codes = torch.stack([head(h) for head in self.code_heads], dim=1)  # (B, K, T, V)
    words = self.word_head(h)
    if targets is None:
        return (codes, words), None
    loss = (F.cross_entropy(codes.flatten(0, 2), targets["codes"].flatten())
            + F.cross_entropy(words.flatten(0, 1), targets["words"].flatten()))
    return (codes, words), loss


DuplexModel.forward = duplex_forward

# %% [markdown]
# Batches for Chapter 05's loop: fresh dialogues, both tracks encoded by the codec. The model's own
# codes and words are shifted right by one step behind start tokens, so each step predicts the
# current frame from the past.

# %% tags=["export=omni/audio/duplex.py"]
class DuplexBatches:
    """Dialogue batches: ({"user", "own", "words"}, {"codes", "words"})."""

    def __init__(self, codec, n_codebooks, seed=0):
        self.codec, self.K, self.rng, self.meta = codec, n_codebooks, random.Random(seed), {}

    @torch.no_grad()
    def encode(self, tracks):
        """(B, samples) tracks -> codes (B, K, frames) on the CPU; the codec runs where it is."""
        device = next(self.codec.parameters()).device
        return self.codec.encode(torch.as_tensor(tracks).to(device))[:, :self.K].cpu()

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """Random dialogues (training) or a fixed set (validation)."""
        import numpy as np
        rng = self.rng if split == "train" else random.Random(10**6)
        dialogues = [make_dialogue(rng.randrange(10**6)) for _ in range(batch_size)]
        user = self.encode(np.stack([d["user"] for d in dialogues]))
        own = self.encode(np.stack([d["model"] for d in dialogues]))
        words = torch.tensor([d["text"] for d in dialogues])
        start = torch.full((batch_size, self.K, 1), self.codec_size())
        batch = {"user": user, "own": torch.cat([start, own[:, :, :-1]], dim=2),
                 "words": torch.cat([torch.full((batch_size, 1), NO_WORD + 1), words[:, :-1]], 1)}
        targets = {"codes": own, "words": words}
        return ({k: v.to(device) for k, v in batch.items()},
                {k: v.to(device) for k, v in targets.items()})

    def codec_size(self):
        """Entries per codebook: the start code is the next number."""
        return len(self.codec.rvq.layers[0].codebook)

# %% [markdown]
# Training, and *running* the model live: step by step, it hears the user's frame and feeds its own
# choices back in, exactly as it would in a real call.

# %% tags=["export=omni/audio/duplex.py"]
def train_duplex(cfg, codec, resume=None, hooks=None, device=DEVICE):
    """Train a full-duplex model on generated dialogues; return (model, data, summary)."""
    from omni.core.logging import make_run_dir
    from omni.core.seed import seed_everything
    from omni.train.loop import train

    seed_everything(cfg.run.seed)
    t = cfg.talker
    codec.to(device)  # every batch is encoded fresh: on a GPU this is most of the speed-up
    data = DuplexBatches(codec, t.n_codebooks, cfg.run.seed)
    model = DuplexModel(t.n_codebooks, data.codec_size(), t.d_model, t.n_layers, t.n_heads)
    return model, data, train(model, data, cfg, hooks, make_run_dir(cfg), resume, device)


@torch.no_grad()
def run_live(model, user_codes):
    """Run the model frame by frame on the user's codes (K, T); return its codes and words."""
    model.eval()
    device = next(model.parameters()).device  # the inputs go where the model is
    user_codes = user_codes.to(device)
    K, T = user_codes.shape
    own = torch.full((1, K, 1), model.V, device=device)
    words = torch.full((1, 1), NO_WORD + 1, device=device)
    for t in range(T):
        (codes, word), _ = model({"user": user_codes[None, :, :t + 1], "own": own, "words": words})
        own = torch.cat([own, codes[0, :, -1].argmax(-1).view(1, K, 1)], dim=2)
        words = torch.cat([words, word[0, -1].argmax().view(1, 1)], dim=1)
    return own[0, :, 1:].cpu(), words[0, 1:].tolist()

# %% [markdown]
# Scoring a run: how many replies are the right word, how fast the model stops after a cut, and
# how long after the user's word it starts to answer.

# %% tags=["export=omni/audio/duplex.py"]
def duplex_scores(model, data, seeds):
    """{"replies right", "stop frames" (one per cut), "answer frames" (one per reply)}."""
    import numpy as np
    right = total = 0
    stops, answers = [], []
    for seed in seeds:
        d = make_dialogue(seed)
        codes, words = run_live(model, data.encode(np.stack([d["user"]]))[0])
        said = [WORDS[w] for w in words if w != NO_WORD]
        wanted = [turn["reply"] for turn in d["turns"]]
        right += sum(a == b for a, b in zip(said, wanted, strict=False))
        total += len(wanted)
        starts = [i for i, w in enumerate(words) if w != NO_WORD]
        answers += [s - t["model_start"] for s, t in zip(starts, d["turns"], strict=False)]
        if d["cut"] is not None:
            target = data.encode(np.stack([d["model"]]))[0]
            matched = [i for i in range(d["cut"], codes.shape[1])
                       if codes[0, i] == target[0, i]]
            stops.append(matched[0] - d["cut"] if matched else None)
    return {"replies right": right / total, "stop frames": stops, "answer frames": answers}

# %% [markdown]
# ## 6. Train it and compare with half duplex
#
# Train on fresh dialogues, then run the model live on 30 dialogues it never heard.

# %%
from omni.audio.duplex import duplex_scores, train_duplex

cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs"])
if SMOKE:  # a quick run saves apart from the real one
    cfg.train.max_steps, cfg.eval.every_steps, cfg.run.name = 10, 10, "ch18-quick"
start = time.perf_counter()
model, data, result = train_duplex(cfg, codec)
print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f} "
      f"in {time.perf_counter() - start:.0f} s")
scores = duplex_scores(model, data, range(10**7, 10**7 + (5 if SMOKE else 30)))
stops = [s for s in scores["stop frames"] if s is not None]
print(f"replies right: {scores['replies right']:.0%}")
print(f"stop after a cut: median {80 * float(np.median(stops)) if stops else float('nan'):.0f} ms, "
      f"{sum(s <= 2 for s in stops)}/{len(scores['stop frames'])} within 160 ms")
print(f"answer start vs. the 0.3 s pause: median "
      f"{80 * float(np.median(scores['answer frames'] or [0])):+.0f} ms")

# %% [markdown]
# **Expected output** (times vary a lot with the machine)
#
# ```text
# step    100 | loss 0.08169 | lr 0.002904
# ...
# step    600 | loss 0.0501 | lr 0.0003 | val_loss 0.04259
# loss 8.27 -> 0.050 in 261 s
# replies right: 95%
# stop after a cut: median 240 ms, 10/26 within 160 ms
# answer start vs. the 0.3 s pause: median +0 ms
# ```
#
# Running live on dialogues it never heard, the model answers with the right word 95% of the time,
# exactly on its learned pause, and stops after a cut-in in about three frames.

# %% [markdown]
# How do the two designs compare? The half-duplex machine waits out its hangover (10 frames of 20 ms)
# before it may think, then thinks; it stops on a cut after the detector's 3 frames. The full-duplex
# model needs no hangover: it learned the 0.3 s pause from data, and it stops within a few of its own
# 80 ms frames.

# %%
half_answer = 10 * 20 + 20 + 200  # hangover + one frame + 200 ms to think of an answer
print(f"half duplex: answers {half_answer} ms after the user stops; stops 60-80 ms after a cut-in")
print(f"full duplex: answers {300 + 80 * float(np.median(scores['answer frames'] or [0])):.0f} ms "
      f"after the user stops (the learned pause); stops in "
      f"{80 * float(np.median(stops)) if stops else float('nan'):.0f} ms (median)")

# %% [markdown]
# **Expected output**
#
# ```text
# half duplex: answers 420 ms after the user stops; stops 60-80 ms after a cut-in
# full duplex: answers 300 ms after the user stops (the learned pause); stops in 240 ms (median)
# ```
#
# The full-duplex model is not faster at stopping here: the energy detector works in 20 ms frames,
# the model in 80 ms frames. Its strengths are elsewhere. It can answer without waiting for a long
# silence, keep listening while it speaks, and learn behaviors a fixed machine cannot express, such
# as short "mm-hm" replies while the user talks (bonus 01). Real systems often combine both: a
# detector for fast barge-in, and a duplex model for natural timing.

# %% [markdown]
# ## 7. The stage and the whole chapter in one command
#
# `omni train duplex` trains the model; it uses Chapter 16's codec named in `talker.codec`. It
# becomes `omni/train/stages/duplex.py`.

# %% tags=["export=omni/train/stages/duplex.py"]
from omni.audio.duplex import train_duplex
from omni.audio.talker import load_codec
from omni.core.device import DEVICE


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Full duplex: one model listens and speaks at once, and yields when interrupted."""
    return train_duplex(cfg, load_codec(cfg.talker.codec, cfg), resume, hooks, device)[2]

# %% [markdown]
# The function below trains a duplex model from a config and runs it live on held-out dialogues. It
# goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Train a full-duplex model from a config; report replies, stops and answer timing."""
    import argparse

    import numpy as np

    from omni.audio.duplex import duplex_scores, train_duplex
    from omni.audio.talker import load_codec
    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE

    parser = argparse.ArgumentParser(description="Chapter 18: full duplex")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, data, result = train_duplex(cfg, load_codec(cfg.talker.codec, cfg),
                                       resume=resolve_resume(args.resume, cfg), device=args.device)
    scores = duplex_scores(model, data, range(10**7, 10**7 + 20))
    stops = [s for s in scores["stop frames"] if s is not None] or [float("nan")]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f}; replies right "
          f"{scores['replies right']:.0%}; median stop after a cut {80 * np.median(stops):.0f} ms")

# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch18-summary",
      f"train.max_steps={10 if SMOKE else 150}", "eval.every_steps=1000"])

# %% [markdown]
# **Expected output** (150 steps; the smoke config uses 600)
#
# ```text
# loss 8.27 -> 0.076; replies right 89%; median stop after a cut 240 ms
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | The assistant answers in the middle of a sentence | Hangover too short; pauses inside speech look like the end | Lengthen the hangover; better, predict the end of the turn (exercise 3) |
# | It feels slow to answer | Hangover plus thinking time add up | Start thinking during the hangover; stream the answer (Chapter 17) |
# | Barge-in triggers on the assistant's own voice | The microphone hears the speaker | Use echo cancellation, or subtract the known output before detection |
# | Loud rooms trigger the detector | Energy alone cannot tell speech from noise | Use a neural detector; raise the start threshold |
# | The duplex model never stops talking | Too few interruptions in training | Generate more overlaps; check stop timing per dialogue |

# %% [markdown]
# ## Scale-up path
#
# - **Real conversations:** duplex training needs two-channel dialogue recordings. Mix synthetic
#   overlaps into real spoken dialogue, as Moshi did, starting from Chapter 17's Thinker–Talker
#   (`configs/full.toml`).
# - **Lower latency:** run the model on a GPU and decode one frame at a time with Mimi, whose
#   decoder streams.
# - **The capstone:** ships half duplex with barge-in by default; this chapter's duplex model is an
#   optional configuration (`duplex.toml`).

# %% [markdown]
# ## Recap
#
# - Voice activity detection with hysteresis and a hangover finds speech in a stream.
# - A turn-taking state machine adds barge-in: stop playback as soon as the user speaks.
# - A full-duplex model reads the user's frame and its own, every 80 ms, and writes its next frame.
# - Inner-monologue text helps the model plan what it says.
# - Measure answer timing and stop timing; they are what people notice in a conversation.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** tune the detector's thresholds for a quiet and a noisy recording.
# 2. **Core:** add backchannel tokens: short "mm" sounds while the user speaks.
# 3. **Stretch:** predict the end of a turn from the last frames, instead of waiting for silence.
#
# ## Further reading
#
# - [Speech language models](../../docs/resources.md#7-modality-components): Moshi and other
#   full-duplex models.
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): how
#   omni models handle real-time conversation.
# - [Serving and inference](../../docs/resources.md#12-serving-and-inference): streaming audio in and
#   out.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
