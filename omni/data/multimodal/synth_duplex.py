# GENERATED from chapters/ch18_duplex/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch18_duplex (see its README for the explanation)."""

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
