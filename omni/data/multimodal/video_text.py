# GENERATED from chapters/ch15_video/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch15_video (see its README for the explanation)."""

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


def clip_questions(shape, colors, beeps):
    """Questions about the picture, the sound, and both at once."""
    during = {b["pitch"]: colors[int(b["time"])] for b in beeps}
    return [{"q": "what shape is it?", "a": shape},
            {"q": "what color was it at the start?", "a": colors[0]},
            {"q": "which beep came first?", "a": min(beeps, key=lambda b: b["time"])["pitch"]},
            {"q": "what color was it during the low beep?", "a": during["low"]},
            {"q": "what color was it during the high beep?", "a": during["high"]}]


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


def clip_examples(clips, tok, cfg, grid, audio_tokens, rng):
    """(examples, frame tensors): one random question per clip, laid out by time."""
    examples, videos = [], []
    for clip in clips:
        frames, layout = av_layout(clip, cfg.video.fps, cfg.video.max_frames, grid, audio_tokens)
        qa = rng.choice(clip["qa"])
        examples.append(build_av_example(tok, layout, qa["q"], qa["a"]))
        videos.append(to_images(list(frames), cfg.vision.image_size))
    return examples, videos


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
