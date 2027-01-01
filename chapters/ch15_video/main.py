# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 15: Video — time and sync
#
# **In one sentence:** you will turn a video with sound into one time-ordered stream of tokens, so a
# model can answer questions about what it saw and heard, and when.
#
# **Everyday analogy:** a film editor lines up the picture track and the sound track by timecode.
# Without that, a slammed door makes its bang a second too late.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Video file] --> B[Frame sampling]
#     A --> C[Sound track]
#     B --> D[Image connector per frame]
#     C --> E[Audio connector]
#     D --> F[Interleave by time]
#     E --> F
#     F --> G[Time-aligned positions]
#     G --> H[Language model]
#     H --> I[Answer]
#     classDef media fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,B,C media
#     class D,E,F,G,H model
#     class I out
# ```
#
# A video is a series of images plus a sound track. Chapters 13 and 14 built connectors for both.
# This chapter adds the two things video needs on top: a **token budget**, because video is long,
# and *time*, so the model knows which sound happened during which picture.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | read and sample video frames, budget tokens for long videos, give tokens time-aligned positions, interleave sound and picture by time, and train a tiny audio-visual model |
# | **You need** | Chapter 13 (images) and Chapter 14 (audio) |
# | **Reading time** | about 75 minutes |
# | **Compute** | about 4 minutes on a laptop CPU. Full run: about 6 hours on one 24 GB GPU. |
# | **Tracks** | required for every track except the practitioner fast path |

# %% [markdown]
# ## Setup
#
# Our clips are synthetic: a shape changes color once a second, while a low beep and a high beep
# sound at random moments. Some questions need only the picture, some only the sound, and one needs
# both, at the same moment. The bundled samples are 5 such clips.

# %%
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
SAMPLES = Path("../../data/samples/video")
clips = [json.loads(line) for line in (SAMPLES / "annotations.jsonl").read_text().splitlines()]
print(len(clips), "clips. First:", clips[0]["events"])
for qa in clips[0]["qa"]:
    print(f"  {qa['q']} -> {qa['a']}")

# %% [markdown]
# **Expected output**
#
# ```text
# 5 clips. First: {'shape': 'square', 'colors': ['yellow', 'red', 'blue', 'yellow'], 'beeps': [{'pitch': 'low', 'time': 3.58}, {'pitch': 'high', 'time': 1.28}]}
#   what shape is it? -> square
#   what color was it at the start? -> yellow
#   which beep came first? -> high
#   what color was it during the low beep? -> yellow
#   what color was it during the high beep? -> red
# ```

# %% [markdown]
# ## 1. Decoding and sampling frames
#
# A video file stores frames compressed, usually 24 to 60 per second. *Decoding* turns them back
# into images. Real files need a video library; we use PyAV (Python bindings to FFmpeg) when it is
# installed. Our synthetic clips are stored as plain arrays (`.npz`), so the chapter runs without
# it. This becomes `omni/video/decode.py`.

# %% tags=["export=omni/video/decode.py"]
from pathlib import Path

import numpy as np


def read_video(path):
    """(frames (T, H, W, 3) uint8, frames per second) from a .npz clip, or a video file via PyAV."""
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path)
        return data["frames"], float(data["fps"])
    try:
        import av
    except ImportError:
        raise ImportError("reading video files needs PyAV: uv sync --group vision-io") from None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
        return np.stack(frames), float(stream.average_rate)

# %% [markdown]
# A model cannot read every frame: 30 frames a second times 49 tokens each is 1,470 tokens a
# second. So we *sample*: a few frames per second (`video.fps`), and never more than a maximum
# (`video.max_frames`). For a long video, the samples spread out evenly over the whole clip. Each
# sample keeps its **timestamp**, which section 3 needs. This becomes `omni/video/sampling.py`.

# %% tags=["export=omni/video/sampling.py"]
import math


def sample_times(duration, fps, max_frames):
    """Sample times in seconds: fps per second, spread evenly if that would exceed max_frames."""
    count = max(1, min(max_frames, math.floor(duration * fps + 1e-9)))
    return [round(i * duration / count, 6) for i in range(count)]


def sample_frames(frames, fps, target_fps, max_frames):
    """(sampled frames, their times): the frame on screen at each sample time."""
    times = sample_times(len(frames) / fps, target_fps, max_frames)
    index = [min(len(frames) - 1, int(t * fps + 1e-6)) for t in times]
    return frames[index], times


def tokens_per_minute(fps, tokens_per_frame, audio_tokens_per_second=0.0):
    """Tokens one minute of video costs: frames times tokens per frame, plus sound."""
    return round(60 * (fps * tokens_per_frame + audio_tokens_per_second))

# %% [markdown]
# Read the first clip and sample it at 2 frames per second.

# %%
from omni.video.decode import read_video
from omni.video.sampling import sample_frames, sample_times

frames, fps = read_video(SAMPLES / clips[0]["video"])
picked, times = sample_frames(frames, fps, target_fps=2, max_frames=32)
print(frames.shape, f"at {fps:g} fps ->", picked.shape, "at times", times)
print("a 10-minute video at 2 fps, at most 32 frames:", sample_times(600, 2, 32)[:4], "...")

# %% [markdown]
# **Expected output**
#
# ```text
# (32, 32, 32, 3) at 8 fps -> (8, 32, 32, 3) at times [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
# a 10-minute video at 2 fps, at most 32 frames: [0.0, 18.75, 37.5, 56.25] ...
# ```

# %% [markdown]
# ## 2. Token budgets for long videos
#
# Budgets decide what a video model can do. Count before you design. The table below uses 49
# tokens per frame (a 224-pixel image with pixel shuffle, as in Chapter 13) and 12.5 sound tokens
# per second (Chapter 14).

# %%
from omni.video.sampling import tokens_per_minute

for fps, per_frame, audio in [(2, 49, 0), (2, 49, 12.5), (1, 49, 12.5), (2, 16, 12.5),
                              (0.5, 49, 12.5)]:
    print(f"{fps:>3} fps x {per_frame:2d} tokens + {audio:4} sound tokens/s: "
          f"{tokens_per_minute(fps, per_frame, audio):6,} tokens per minute")

# %% [markdown]
# **Expected output**
#
# ```text
#   2 fps x 49 tokens +    0 sound tokens/s:  5,880 tokens per minute
#   2 fps x 49 tokens + 12.5 sound tokens/s:  6,630 tokens per minute
#   1 fps x 49 tokens + 12.5 sound tokens/s:  3,690 tokens per minute
#   2 fps x 16 tokens + 12.5 sound tokens/s:  2,670 tokens per minute
# 0.5 fps x 49 tokens + 12.5 sound tokens/s:  2,220 tokens per minute
# ```
#
# An hour at 2 frames per second is about 400,000 tokens, far beyond a small model's context. Long
# video needs fewer frames, fewer tokens per frame, or both. Bonus 01 works through the options.

# %% [markdown]
# ## 3. Positions that know the time
#
# Chapter 06's rotary positions give every token one number: its place in the sequence. That is a
# poor fit here. A frame's patches lie on a 2-D grid, and a sound token belongs to a moment in time,
# not to a slot after the picture.
#
# **Multimodal rotary positions (M-RoPE)**, from Qwen's 2024 vision models, give each token three
# numbers: time, row and column. The rotation pairs of each head are split into three groups; each
# group rotates by one of the three numbers. Qwen2.5-Omni made the time number *real time*: one step per 40
# milliseconds, for frames and sounds alike. So a beep and the frame on screen at that moment get
# the same time number, wherever they sit in the sequence.
#
# For text, all three numbers are equal and count up as usual. Then M-RoPE is exactly ordinary
# rotary positions, so a text-only model loses nothing. This becomes `omni/nn/modern/mrope.py`.

# %% tags=["export=omni/nn/modern/mrope.py"]
import torch

TICKS_PER_SECOND = 25  # one time step per 40 ms, as in Qwen2.5-Omni


def mrope_angles(positions, head_dim, base=10000.0, sections=(2, 1, 1)):
    """(3, T) or (B, 3, T) time/row/column ids -> (cos, sin) of shape (..., T, head_dim // 2)."""
    half = head_dim // 2
    theta = 1.0 / base ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim)
    sizes = [half * s // sum(sections) for s in sections]
    sizes[0] += half - sum(sizes)  # pairs for time, rows and columns
    axis = torch.repeat_interleave(torch.arange(3, device=positions.device),
                                   torch.tensor(sizes, device=positions.device))
    chosen = positions.float().index_select(-2, axis)  # (..., half, T): each pair's own id
    angles = chosen.transpose(-1, -2) * theta
    return angles.cos(), angles.sin()

# %% [markdown]
# Now the ids themselves. A layout lists what comes in order: text, frames (with their time and
# patch grid), or sound tokens (with their times). Media placed at offset `start` gets time ids
# `start + round(seconds × 25)`; text after media continues from the largest id so far, plus one.
#
# **By hand:** take start 0 and a 2 × 2 frame at 0.5 s. Its time ids are all 12 (0.5 × 25 = 12.5,
# rounded to even), its rows 0, 0, 1, 1 and its columns 0, 1, 0, 1. A sound token at 0.48 s also
# gets time 12.

# %% tags=["export=omni/nn/modern/mrope.py"]
def layout_positions(layout, start=0):
    """(3, T) ids for a layout of ("text", n), ("frame", t, rows, cols), ("audio", times)."""
    ids, after = [], start  # `after`: where the next text token starts
    for item in layout:
        if item[0] == "text":
            ids += [(p, p, p) for p in range(after, after + item[1])]
            after += item[1]
        elif item[0] == "frame":
            _, seconds, rows, cols = item
            tick = start + round(seconds * TICKS_PER_SECOND)
            ids += [(tick, start + r, start + c) for r in range(rows) for c in range(cols)]
            after = max(after, tick + 1, start + max(rows, cols))
        else:  # audio: one token per given time
            for seconds in item[1]:
                tick = start + round(seconds * TICKS_PER_SECOND)
                ids.append((tick, tick, tick))
                after = max(after, tick + 1)
    return torch.tensor(ids, dtype=torch.long).T

# %% [markdown]
# Check the hand example, and check that M-RoPE on text equals Chapter 06's rotary positions.

# %%
from omni.nn.modern.mrope import layout_positions, mrope_angles
from omni.nn.modern.rope import rope_cache

ids = layout_positions([("frame", 0.5, 2, 2), ("audio", [0.48]), ("text", 2)])
print(ids.tolist())
text_ids = layout_positions([("text", 10)])
cos, sin = mrope_angles(text_ids, 16)
ref_cos, ref_sin = rope_cache(10, 16)
print("text-only equals ordinary rotary positions:",
      torch.allclose(cos, ref_cos) and torch.allclose(sin, ref_sin))

# %% [markdown]
# **Expected output**
#
# ```text
# [[12, 12, 12, 12, 12, 13, 14], [0, 0, 1, 1, 12, 13, 14], [0, 1, 0, 1, 12, 13, 14]]
# text-only equals ordinary rotary positions: True
# ```

# %% [markdown]
# ## 4. Interleaving sound and picture
#
# Time ids tell the model *when*; the order in the sequence matters too, because a causal model
# reads left to right. If all frames came first and all sound after, the model would read the end
# of the video before the start of its sound. Qwen2.5-Omni interleaves in **chunks** of 2 seconds:
# the frames of the chunk, then the sound of the chunk, then the next chunk. This becomes
# `omni/video/interleave.py`.

# %% tags=["export=omni/video/interleave.py"]
def interleave(frame_times, audio_times, chunk=2.0, rows=1, cols=1):
    """A layout with each chunk's frames, then its sound tokens, in time order."""
    last = max(frame_times + audio_times + [0.0])
    layout = []
    for k in range(int(last // chunk) + 1):
        lo, hi = k * chunk, (k + 1) * chunk
        layout += [("frame", t, rows, cols) for t in frame_times if lo <= t < hi]
        sounds = [t for t in audio_times if lo <= t < hi]
        layout += [("audio", sounds)] if sounds else []
    return layout


def layout_tokens(layout):
    """The placeholder name of every token in a layout: 'video', 'audio' or 'text'."""
    names = {"frame": "video", "audio": "audio", "text": "text"}
    out = []
    for item in layout:
        count = item[2] * item[3] if item[0] == "frame" else len(item[1]) if item[0] == "audio" \
            else item[1]
        out += [names[item[0]]] * count
    return out

# %% [markdown]
# Lay out 4 seconds with frames at 2 per second and sound tokens at 2 per second, to keep it short.

# %%
from omni.video.interleave import interleave, layout_tokens

layout = interleave([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], [i / 2 for i in range(8)])
print([(item[0], item[1]) for item in layout])
print("".join({"video": "V", "audio": "a"}[t] for t in layout_tokens(layout)))

# %% [markdown]
# **Expected output**
#
# ```text
# [('frame', 0.0), ('frame', 0.5), ('frame', 1.0), ('frame', 1.5), ('audio', [0.0, 0.5, 1.0, 1.5]), ('frame', 2.0), ('frame', 2.5), ('frame', 3.0), ('frame', 3.5), ('audio', [2.0, 2.5, 3.0, 3.5])]
# VVVVaaaaVVVVaaaa
# ```

# %% [markdown]
# ## 5. Audio-visual clips and questions
#
# Each clip lasts 4 seconds. A large shape fills the frame and changes color once a second; a low
# beep and a high beep each sound once, in different seconds. Five questions follow from the events,
# so every answer is right by construction. Two need only the picture, one only the sound, and two need
# both: "what color was it during the high beep?" This becomes
# `omni/data/multimodal/video_text.py`.

# %% tags=["export=omni/data/multimodal/video_text.py"]
import json
import random
from pathlib import Path

import numpy as np
import torch

from omni.audio.mel import read_wav
from omni.core.device import DEVICE
from omni.data.multimodal.audio_text import batch_features
from omni.data.multimodal.collate import IGNORE, to_images
from omni.data.multimodal.image_text import COLORS, SHAPES, draw
from omni.nn.modern.mrope import layout_positions
from omni.video.decode import read_video
from omni.video.interleave import interleave, layout_tokens
from omni.video.sampling import sample_frames

BEEP_HZ = {"low": 440.0, "high": 880.0}


def make_clip(seed, seconds=4, fps=8, size=32, rate=16000):
    """A clip: a shape changes color each second; a low and a high beep sound once each."""
    rng = random.Random(seed)
    shape = rng.choice(SHAPES)
    colors = [rng.choice(list(COLORS)) for _ in range(seconds)]
    frames = np.full((seconds * fps, size, size, 3), 245, dtype=np.uint8)
    for i, frame in enumerate(frames):  # draw large: one cell of a canvas twice the frame's size
        canvas = np.full((2 * size, 2 * size, 3), 245, dtype=np.uint8)
        draw(canvas, shape, colors[i // fps], 0)
        frame[:] = canvas[:size, :size]
    beeps = [{"pitch": pitch, "time": round(second + rng.uniform(0.1, 0.6), 2)}
             for pitch, second in zip(("low", "high"), rng.sample(range(seconds), 2), strict=True)]
    t = np.arange(seconds * rate) / rate
    audio = np.random.default_rng(seed).normal(0, 0.005, len(t))
    for beep in beeps:
        on = (t >= beep["time"]) & (t < beep["time"] + 0.3)
        audio[on] += 0.3 * np.sin(2 * np.pi * BEEP_HZ[beep["pitch"]] * t[on])
    return {"frames": frames, "fps": fps, "audio": audio.astype(np.float32), "sample_rate": rate,
            "events": {"shape": shape, "colors": colors, "beeps": beeps},
            "qa": clip_questions(shape, colors, beeps)}

# %% [markdown]
# The questions come straight from the events. The color during a beep is the color of the second in
# which the beep starts; beeps never cross into the next second.

# %% tags=["export=omni/data/multimodal/video_text.py"]
def clip_questions(shape, colors, beeps):
    """Questions about the picture, the sound, and both at once."""
    during = {b["pitch"]: colors[int(b["time"])] for b in beeps}
    return [{"q": "what shape is it?", "a": shape},
            {"q": "what color was it at the start?", "a": colors[0]},
            {"q": "which beep came first?", "a": min(beeps, key=lambda b: b["time"])["pitch"]},
            {"q": "what color was it during the low beep?", "a": during["low"]},
            {"q": "what color was it during the high beep?", "a": during["high"]}]

# %% [markdown]
# Reading the bundled clips, and turning one clip and one question into a training example. The
# example lays out the clip by time (frames and sound in 2-second chunks), then the question and
# the answer. Its position ids come from section 3.

# %% tags=["export=omni/data/multimodal/video_text.py"]
def load_clips(path):
    """Clips from an annotations.jsonl file; file paths are relative to that file."""
    path, clips = Path(path), []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        frames, fps = read_video(path.parent / record["video"])
        audio, rate = read_wav(path.parent / record["audio"])
        clips.append({**record, "frames": frames, "fps": fps, "audio": audio.numpy(),
                      "sample_rate": rate})
    return clips


def av_layout(clip, fps, max_frames, grid, audio_tokens):
    """(sampled frames, layout): frames and sound tokens of a clip, interleaved by time."""
    frames, times = sample_frames(clip["frames"], clip["fps"], fps, max_frames)
    seconds = len(clip["audio"]) / clip["sample_rate"]
    sound = [round(i * seconds / audio_tokens, 4) for i in range(audio_tokens)]
    return frames, interleave(times, sound, rows=grid, cols=grid)


def build_av_example(tok, layout, question, answer):
    """(ids, labels, positions (3, T)) for a laid-out clip, a question and its answer."""
    media = [tok.special[f"<|{name}|>"] for name in layout_tokens(layout)]
    prompt, target = tok.encode(question), tok.encode(" " + answer) + [tok.special["<|eos|>"]]
    full = media + prompt + target
    positions = layout_positions(layout + [("text", len(prompt) + len(target))])
    labels = [IGNORE] * (len(media) + len(prompt)) + target
    return full[:-1], labels[1:], positions[:, :-1]  # each position predicts the next token

# %% [markdown]
# Each clip in a batch becomes one example: its frames and sound laid out by time, and one of its
# questions, picked at random.

# %% tags=["export=omni/data/multimodal/video_text.py"]
def clip_examples(clips, tok, cfg, grid, audio_tokens, rng):
    """(examples, frame tensors): one random question per clip, laid out by time."""
    examples, videos = [], []
    for clip in clips:
        frames, layout = av_layout(clip, cfg.video.fps, cfg.video.max_frames, grid, audio_tokens)
        qa = rng.choice(clip["qa"])
        examples.append(build_av_example(tok, layout, qa["q"], qa["a"]))
        videos.append(to_images(list(frames), cfg.vision.image_size))
    return examples, videos

# %% [markdown]
# Batches for Chapter 05's loop. Every clip has the same length, so every example has the same
# number of frames and sound tokens. Padding after the answer continues the position ids, which
# keeps them increasing.

# %% tags=["export=omni/data/multimodal/video_text.py"]
class VideoTextBatches:
    """Audio-visual batches: ({"input_ids", "positions", "video", "audio"}, labels)."""

    def __init__(self, source, tok, grid, audio_tokens_for, cfg, seed=0):
        self.tok, self.grid, self.audio_tokens_for, self.cfg = tok, grid, audio_tokens_for, cfg
        self.rng = random.Random(seed)
        clips = None if source == "synthetic:av-shapes" else load_clips(source)
        held_out = max(1, len(clips) // 10) if clips else 0
        self.train = clips[held_out:] if clips else None
        self.val = clips[:held_out] if clips else [make_clip(10**6 + i) for i in range(64)]
        self.meta = {"vocab_size": tok.vocab_size}

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """One random question for each of batch_size clips."""
        if split == "train" and self.train is None:
            chosen = [make_clip(self.rng.randrange(10**6)) for _ in range(batch_size)]
        else:
            chosen = [self.rng.choice(self.train if split == "train" else self.val)
                      for _ in range(batch_size)]
        mel, _ = batch_features([c["audio"] for c in chosen], self.cfg.audio.window_seconds)
        examples, videos = clip_examples(chosen, self.tok, self.cfg, self.grid,
                                         self.audio_tokens_for(mel), self.rng)
        ids, labels, positions = collate_av(examples, self.tok.special["<|pad|>"])
        batch = {"input_ids": ids, "positions": positions, "video": torch.stack(videos),
                 "audio": mel}
        return {k: t.to(device) for k, t in batch.items()}, labels.to(device)

# %% [markdown]
# Padding the examples of a batch to one length. The position ids of the padding continue from
# the last real token.

# %% tags=["export=omni/data/multimodal/video_text.py"]
def collate_av(examples, pad_id):
    """Pad (ids, labels, positions) examples to one length; positions keep counting up."""
    width = max(len(ids) for ids, _, _ in examples)
    ids = torch.full((len(examples), width), pad_id)
    labels = torch.full((len(examples), width), IGNORE)
    positions = torch.zeros(len(examples), 3, width, dtype=torch.long)
    for row, (x, y, p) in enumerate(examples):
        ids[row, :len(x)], labels[row, :len(y)] = torch.tensor(x), torch.tensor(y)
        extra = p[:, -1:] + torch.arange(1, width - p.shape[1] + 1)
        positions[row] = torch.cat([p, extra], dim=1)
    return ids, labels, positions

# %% [markdown]
# ## 6. The audio-visual model
#
# Almost everything already exists. A **video connector** runs Chapter 13's image connector on every
# sampled frame and joins the results in time order. Chapter 14's audio connector handles the sound.
# Chapter 13's multimodal model fills the `<|video|>` slots with frame vectors and the `<|audio|>`
# slots with sound vectors, each in order, so the interleaved layout comes out right by itself.
#
# The one new piece: the model takes its rotation angles from the time, row and column ids, through
# the `rope` input that Chapter 06's model accepts. This becomes `omni/video/avlm.py`.

# %% tags=["export=omni/video/avlm.py"]
import shutil

import torch
import torch.nn as nn

from omni.audio.speech_lm import AudioConnector, build_audio_encoder
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.multimodal.audio_text import batch_features
from omni.data.multimodal.collate import to_images
from omni.data.multimodal.video_text import VideoTextBatches, av_layout, make_clip
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.nn.modern.mrope import layout_positions, mrope_angles
from omni.train.loop import train
from omni.video.interleave import layout_tokens
from omni.vision.vlm import ImageConnector, MultimodalLM, build_encoder, initialize, stage_tokenizer


class VideoConnector(nn.Module):
    """Chapter 13's image connector on every frame: (B, F, 3, H, W) -> (B, F * n, d_model)."""

    def __init__(self, frames):
        super().__init__()
        self.frames = frames

    def n_tokens_for(self, video):
        """Tokens for a batch of sampled frames."""
        return video.shape[1] * self.frames.n_tokens

    def forward(self, video):
        """Encode all frames at once, then put them back in time order per clip."""
        out = self.frames(video.flatten(0, 1))
        return out.reshape(video.shape[0], -1, out.shape[-1])

# %% [markdown]
# The model itself is Chapter 13's, with one change: it turns the time, row and column ids into
# rotation angles and hands them to the language model.

# %% tags=["export=omni/video/avlm.py"]
class AVModel(MultimodalLM):
    """A multimodal model whose rotary angles come from time, row and column ids."""

    def forward(self, batch, targets=None, cache=None, rope=None):
        """batch also holds "positions" (B, 3, T); they set the rotation of every token."""
        c = self.lm.config
        rope = mrope_angles(batch["positions"], c.d_model // c.n_heads, c.rope_base)
        return super().forward(batch, targets, cache=cache, rope=rope)

# %% [markdown]
# Building, answering and scoring. Answers are short, so writing one recomputes the whole sequence
# for each new token instead of using a cache; the time ids of new text tokens just keep counting.

# %% tags=["export=omni/video/avlm.py"]
def build_av_model(cfg, tok):
    """An AVModel with video and audio connectors, sized and initialized from the config."""
    cfg.model.vocab_size = tok.vocab_size
    d = cfg.model.d_model
    image = ImageConnector(build_encoder(cfg.vision), d, cfg.vision.projector,
                           cfg.vision.token_compress)
    audio = AudioConnector(build_audio_encoder(cfg.audio), d, cfg.audio.frame_rate_hz)
    model = AVModel(ModernGPT(ModernConfig.from_config(cfg)),
                    {"video": VideoConnector(image), "audio": audio},
                    {"video": tok.special["<|video|>"], "audio": tok.special["<|audio|>"]})
    frozen = ((["vision.encoder"] if cfg.vision.freeze_encoder else [])
              + (["audio.encoder"] if cfg.audio.freeze_encoder else []))
    return initialize(model, cfg, frozen)

# %% [markdown]
# Answering one question about one clip, greedily.

# %% tags=["export=omni/video/avlm.py"]
@torch.no_grad()
def av_answer(model, tok, clip, question, cfg, max_new_tokens=6):
    """Greedy answer to a question about one clip."""
    model.eval()
    device = next(model.parameters()).device
    mel = batch_features([clip["audio"]], cfg.audio.window_seconds)[0].to(device)
    grid = int(model.connectors["video"].frames.n_tokens ** 0.5)
    frames, layout = av_layout(clip, cfg.video.fps, cfg.video.max_frames, grid,
                               model.connectors["audio"].n_tokens_for(mel))
    video = to_images(list(frames), cfg.vision.image_size)[None].to(device)
    ids = [tok.special[f"<|{n}|>"] for n in layout_tokens(layout)] + tok.encode(question)
    out, eos, text = [], tok.special["<|eos|>"], len(ids) - len(layout_tokens(layout))
    for _ in range(max_new_tokens):
        positions = layout_positions(layout + [("text", text + len(out))])[None].to(device)
        batch = {"input_ids": torch.tensor([ids + out], device=device), "positions": positions,
                 "video": video, "audio": mel}
        token = int(model(batch)[0][0, -1].argmax())
        if token == eos:
            break
        out.append(token)
    return tok.decode(out).strip()

# %% [markdown]
# Training reuses the shared stage body, and scoring splits accuracy by kind of question.

# %% tags=["export=omni/video/avlm.py"]
def av_text(cfg, count=500):
    """Question-answer text, for training a tokenizer."""
    return "\n".join(qa["q"] + " " + qa["a"] for i in range(count)
                     for qa in make_clip(10**7 + i)["qa"])


def train_av(cfg, resume=None, hooks=None, device=DEVICE):
    """Train an audio-visual model on data.path; return (model, tok, data, summary)."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = stage_tokenizer(cfg, run_dir, av_text)
    model = build_av_model(cfg, tok)
    source = cfg.data.path or "synthetic:av-shapes"
    source = source if source.startswith("synthetic:") else str(cfg.resolve(source))
    grid = int(model.connectors["video"].frames.n_tokens ** 0.5)
    data = VideoTextBatches(source, tok, grid, model.connectors["audio"].n_tokens_for, cfg,
                            cfg.run.seed)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, data, summary


def av_accuracy(model, tok, clips, cfg):
    """{question: share answered exactly right} over clips, plus "all"."""
    scores = {}
    for clip in clips:
        for qa in clip["qa"]:
            right = av_answer(model, tok, clip, qa["q"], cfg) == qa["a"]
            scores.setdefault(qa["q"], []).append(right)
    scores["all"] = [x for v in scores.values() for x in v]
    return {q: sum(v) / len(v) for q, v in scores.items()}

# %% [markdown]
# ## 7. Train a tiny audio-visual model
#
# Train everything from scratch on fresh clips: a small Vision Transformer for the frames, a small
# audio encoder for the sound, and a small language model. Then score each kind of question on clips
# the model never saw.

# %%
from omni.core.config import load_config
from omni.data.multimodal.video_text import load_clips
from omni.video.avlm import av_accuracy, train_av

cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs"])
if SMOKE:  # a quick run saves apart from the real one
    cfg.train.max_steps, cfg.eval.every_steps, cfg.run.name = 30, 30, "ch15-quick"
start = time.perf_counter()
model, tok, data, result = train_av(cfg)
print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f} "
      f"in {time.perf_counter() - start:.0f} s")
for question, score in av_accuracy(model, tok, data.val[:32], cfg).items():
    print(f"{score:5.0%}  {question}")

# %% [markdown]
# **Expected output** (about 2.5 minutes; the sound and cross-modal scores vary between runs)
#
# ```text
# step    500 | loss 0.1491 | lr 0.002393 | val_loss 0.1545
# step   1000 | loss 0.09599 | lr 0.001011 | val_loss 0.1341
# step   1500 | loss 0.1313 | lr 0.0003 | val_loss 0.1062
# loss 5.69 -> 0.13 in 143 s
#  100%  what shape is it?
#  100%  what color was it at the start?
#   50%  which beep came first?
#   44%  what color was it during the low beep?
#   53%  what color was it during the high beep?
#   69%  all
# ```
#
# The picture questions are solved. The other three show how hard sound and time are for a tiny
# model. "Which beep came first?" is a yes-or-no choice, and runs with the same settings land
# anywhere from 50% (chance) to 100%: the model either finds the trick in time or not. The two
# questions that need both senses at the same moment reach about half, twice chance, so the model
# is starting to line up sound and picture. More steps, a wider audio encoder, or a curriculum that
# asks the sound question more often all help; the exercises suggest ways to test which part of the
# design matters.

# %% [markdown]
# ## 8. The stage and the whole chapter in one command
#
# `omni train av-sft` trains the audio-visual model from a config. It becomes
# `omni/train/stages/av_sft.py`.

# %% tags=["export=omni/train/stages/av_sft.py"]
from omni.core.device import DEVICE
from omni.video.avlm import train_av


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Audio-visual tuning: answer questions about short clips with sound."""
    return train_av(cfg, resume, hooks, device)[3]

# %% [markdown]
# The function below trains a model from a config and scores it on the 5 bundled clips and on
# held-out synthetic clips. It goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Train an audio-visual model from a config and report accuracy per kind of question."""
    import argparse

    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.data.multimodal.video_text import load_clips
    from omni.video.avlm import av_accuracy, train_av

    parser = argparse.ArgumentParser(description="Chapter 15: time and sync")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, tok, data, result = train_av(cfg, resume=resolve_resume(args.resume, cfg),
                                       device=args.device)
    clips = load_clips(cfg.resolve("data/samples/video/annotations.jsonl")) + data.val[:27]
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.2f}")
    for question, score in av_accuracy(model, tok, clips, cfg).items():
        print(f"{score:5.0%}  {question}")

# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch15-summary",
      f"train.max_steps={20 if SMOKE else 200}", "eval.every_steps=1000"])

# %% [markdown]
# **Expected output** (200 steps; the 5 bundled clips plus 27 held-out ones)
#
# ```text
# loss 5.69 -> 0.13
#   72%  what shape is it?
#  100%  what color was it at the start?
#   41%  which beep came first?
#   31%  what color was it during the low beep?
#   44%  what color was it during the high beep?
#   57%  all
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Out of memory on longer videos | Too many frames or tokens per frame | Lower `video.fps` or `video.max_frames`; compress more |
# | The model cannot say when something happened | Positions ignore time, or sound and picture are not interleaved | Use time-aligned ids and chunked interleaving |
# | Answers about sound ignore the picture (or the reverse) | One sense is much easier to learn, so the model relies on it | Balance the questions; check accuracy per kind of question |
# | A fast event is missed | Frame sampling skipped it | Sample more often around motion, or use the sound to choose frames |
# | Sound and picture drift apart | Audio and video tracks start at different times | Read both timestamps from the file; align before sampling |

# %% [markdown]
# ## Scale-up path
#
# - **Real clips:** start from Chapter 14's speech-in model (`train.init_from =
#   "artifact:ch14/speech-in"`) with the reused SigLIP2 encoder, and tune on an audio-visual
#   question set (`configs/full.toml`).
# - **Longer videos:** fewer frames per second, more compression per frame, and a larger context
#   (bonus 01).
# - **The capstone:** Part V puts these connectors and the Talker from Part IV into one omni model.

# %% [markdown]
# ## Recap
#
# - Decode video, then sample a few frames per second, each with its timestamp.
# - Budget tokens first: frames per second times tokens per frame, plus sound.
# - Time-aligned rotary positions give sound and frames from the same moment the same time id.
# - Interleave sound and picture in chunks, so a causal model reads them in order.
# - Chapter 13's multimodal model handles video and sound together with no change.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** compute how many tokens a video costs under different settings.
# 2. **Core:** sample frames where the picture changes, instead of at a fixed rate.
# 3. **Stretch:** add a question type that asks *when* something happened.
#
# ## Further reading
#
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures):
#   Qwen2.5-Omni introduced time-aligned rotary positions and chunked interleaving.
# - [Modality components](../../docs/resources.md#7-modality-components): video encoders and
#   video-language models.
# - [Multimodal datasets](../../docs/resources.md#10-multimodal-datasets): audio-visual question sets.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
