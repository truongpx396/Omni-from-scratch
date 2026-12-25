# GENERATED from chapters/ch17_speech_out/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch17_speech_out (see its README for the explanation)."""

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
