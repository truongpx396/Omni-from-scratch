# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from omni.audio.mel import log_mel, read_wav
from omni.core.device import DEVICE
from omni.data.multimodal.collate import build_example, collate

LETTERS = "abcdefghijklmnopqrstuvwxyz"
TONE_HZ = {c: 300 * 1.06 ** i for i, c in enumerate(LETTERS)}  # one pitch per letter: 300-1290 Hz
ALPHABET = " " + LETTERS + "'"  # characters a transcript may use; CTC adds "blank" as class 0


def tone(letter, seconds, rate, rng):
    """One letter: a sine at the letter's pitch, faded in and out over 10 ms."""
    t = np.arange(int(rate * seconds)) / rate
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    return rng.uniform(0.2, 0.4) * fade * np.sin(2 * np.pi * TONE_HZ[letter] * t + rng.random() * 6)


def make_tone_utterance(seed, rate=16000, vocabulary=None):
    """{"audio": float32 samples, "text": "abc de"}: 1 to 3 words, random or from vocabulary."""
    rng = random.Random(seed)
    words = [rng.choice(vocabulary) if vocabulary else
             "".join(rng.choice(LETTERS) for _ in range(rng.randint(2, 5)))
             for _ in range(rng.randint(1, 3))]
    silence = lambda lo, hi: np.zeros(int(rate * rng.uniform(lo, hi)))  # noqa: E731
    pieces = [silence(0.05, 0.2)]
    for i, word in enumerate(words):
        pieces += [silence(0.15, 0.25)] if i else []
        for letter in word:
            pieces += [tone(letter, rng.uniform(0.08, 0.14), rate, rng), silence(0.02, 0.03)]
    audio = np.concatenate(pieces + [silence(0.05, 0.2)])
    audio += np.random.default_rng(seed).normal(0, 0.01, len(audio))
    return {"audio": audio.astype(np.float32), "text": " ".join(words)}


COMMANDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")


def synthetic(source, seed):
    """One utterance of a synthetic source: 'synthetic:tones' (random letters) or ':commands'."""
    vocabulary = COMMANDS if source == "synthetic:commands" else None
    return make_tone_utterance(seed, vocabulary=vocabulary)


def text_to_ids(text):
    """Characters -> ids 1..len(ALPHABET); 0 is reserved for the CTC blank."""
    return [ALPHABET.index(c) + 1 for c in text.lower() if c in ALPHABET]


def ids_to_text(ids):
    """The inverse of text_to_ids (blanks must already be removed)."""
    return "".join(ALPHABET[i - 1] for i in ids)


def load_audio_records(path):
    """Records from a transcripts.jsonl file; audio paths are relative to that file."""
    path, records = Path(path), []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        samples, rate = read_wav(path.parent / record["audio"])
        assert rate == 16000, f"{record['audio']}: resample to 16 kHz first"
        records.append({**record, "audio": samples.numpy()})
    return records


def batch_features(waves, window=0.0):
    """Pad waveforms to one length (at least window seconds) -> (log-mel, true frame counts)."""
    waves = [torch.as_tensor(w) for w in waves]
    longest = max(max(len(w) for w in waves), int(window * 16000))
    mel = log_mel(torch.stack([F.pad(w, (0, longest - len(w))) for w in waves]))
    return mel, torch.tensor([len(w) // 160 for w in waves])


class AudioTextBatches:
    """Speech batches for Chapter 05's loop: CTC targets ('ctc') or speech-in prompts ('lm')."""

    def __init__(self, source, mode="ctc", tok=None, tokens_for=None, seed=0, window=0.0):
        self.mode, self.tok, self.tokens_for, self.rng = mode, tok, tokens_for, random.Random(seed)
        self.window = window  # pad every clip to this many seconds: same input in training and use
        self.source = source
        records = None if source.startswith("synthetic:") else load_audio_records(source)
        held_out = max(1, len(records) // 10) if records else 0
        self.train = records[held_out:] if records else None
        self.val = (records[:held_out] if records
                    else [synthetic(source, 10**6 + i) for i in range(128)])
        self.meta = {"vocab_size": tok.vocab_size if tok else len(ALPHABET) + 1}

    def get_batch(self, split, batch_size, seq_len=None, device=DEVICE):
        """A random batch: features plus CTC targets, or features plus prompt ids and labels."""
        if split == "train" and self.train is None:
            chosen = [synthetic(self.source, self.rng.randrange(10**6)) for _ in range(batch_size)]
        else:
            pool = self.train if split == "train" else self.val
            chosen = [self.rng.choice(pool) for _ in range(batch_size)]
        mel, lengths = batch_features([r["audio"] for r in chosen], self.window)
        if self.mode == "ctc":
            ids = [torch.tensor(text_to_ids(r["text"])) for r in chosen]
            targets = {"ids": torch.nn.utils.rnn.pad_sequence(ids, batch_first=True).to(device),
                       "lengths": torch.tensor([len(i) for i in ids]).to(device)}
            return {"mel": mel.to(device), "mel_lengths": lengths.to(device)}, targets
        counts = {"<|audio|>": self.tokens_for(mel)}
        examples = [build_example(self.tok, "<|audio|>transcribe:", " " + r["text"], counts)
                    for r in chosen]
        ids, labels, _ = collate(examples, self.tok.special["<|pad|>"])
        return {"input_ids": ids.to(device), "audio": mel.to(device)}, labels.to(device)
