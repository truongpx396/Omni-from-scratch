# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 14: Audio — hearing speech
#
# **In one sentence:** you will turn sound waves into pictures of pitch over time, build an encoder
# that listens to them, and teach a model to write down what it hears.
#
# **Everyday analogy:** a piano roll shows which notes play at each moment. A spectrogram is the
# same idea for any sound, and a speech model learns to read it.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Waveform] --> B[Short-time Fourier transform]
#     B --> C[Log-mel spectrogram]
#     C --> D[Audio encoder]
#     D --> E[Character head and CTC]
#     D --> F[Frame stacking and projector]
#     F --> G[Language model]
#     E --> H[Transcript]
#     G --> I[Text answer]
#     classDef media fill:#dbe9ff,stroke:#1565c0
#     classDef model fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,B,C media
#     class D,E,F,G model
#     class H,I out
# ```
#
# Speech recognition turns sound into text. You will compute the standard input features from
# scratch, build an encoder, and train it with the **Connectionist Temporal Classification (CTC)**
# loss. Then you will plug an encoder into Chapter 13's multimodal model, so a language model can
# read sound the way it read images.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | read audio, compute a log-mel spectrogram from scratch, build an audio encoder, train speech recognition with CTC, measure word error rate, reuse the Whisper encoder, and build a speech-in language model |
# | **You need** | Chapter 13 (the multimodal model) and Chapter 06 (the modern model) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 4 minutes on a laptop CPU. Full run: about 8 hours on one 24 GB GPU. |
# | **Tracks** | required for every track except the practitioner fast path |

# %% [markdown]
# ## Setup
#
# The bundled samples are 30 short clips of read English from LibriSpeech, with transcripts. Audio
# files store **samples**: the air pressure measured many times a second. Speech models usually use
# 16,000 samples per second (16 kHz). Python's standard library can read the Waveform Audio File
# Format (WAV).

# %%
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
SAMPLES = Path("../../data/samples/audio")
clips = [json.loads(line) for line in (SAMPLES / "transcripts.jsonl").read_text().splitlines()]
print(len(clips), "clips,", round(sum(c["seconds"] for c in clips)), "seconds in total")
print(clips[0])

# %% [markdown]
# **Expected output**
#
# ```text
# 30 clips, 106 seconds in total
# {'audio': '1272-141231-0013.wav', 'text': 'the twenties', 'seconds': 1.64, 'speaker': 1272, 'source': 'librispeech dev-clean'}
# ```

# %% [markdown]
# ## 1. Waveforms
#
# A WAV file holds a header and then the samples, here as 16-bit integers from −32,768 to 32,767.
# We divide by 32,768 to get floats between −1 and 1. This becomes `omni/audio/mel.py`.

# %% tags=["export=omni/audio/mel.py"]
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def read_wav(path):
    """A 16-bit PCM WAV file -> (mono float32 samples in [-1, 1], sample rate)."""
    with wave.open(str(Path(path)), "rb") as f:
        assert f.getsampwidth() == 2, "only 16-bit WAV files"
        rate, channels, raw = f.getframerate(), f.getnchannels(), f.readframes(f.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return torch.from_numpy(samples), rate

# %% [markdown]
# Read the first clip and look at its loudest part.

# %%
from omni.audio.mel import read_wav

wav, rate = read_wav(SAMPLES / clips[0]["audio"])
print(f"{len(wav):,} samples at {rate} Hz = {len(wav) / rate:.2f} s, "
      f"loudest {wav.abs().max():.2f}")

# %% [markdown]
# **Expected output**
#
# ```text
# 26,239 samples at 16000 Hz = 1.64 s, loudest 0.45
# ```

# %% [markdown]
# ## 2. From waves to frequencies: the short-time Fourier transform
#
# Speech sounds differ in which **frequencies** they contain: an "s" is high and hissy, a vowel has
# strong low tones. The **Fourier transform** measures how much of each frequency a signal has. Done
# over the whole clip, it would mix all sounds together. So we cut the signal into short
# overlapping **frames** and transform each one: the short-time Fourier transform (STFT).
#
# Speech models use frames of 25 ms (400 samples) every 10 ms (160 samples), so 100 frames per
# second. Each frame is multiplied by a **Hann window**, a smooth bump that fades the edges, so
# cutting does not create false frequencies.

# %% tags=["export=omni/audio/mel.py"]
def stft(x, n_fft=400, hop=160):
    """(..., samples) -> (..., n_fft // 2 + 1 frequencies, frames), complex, like torch.stft."""
    shape, length = x.shape[:-1], x.shape[-1]
    flat = F.pad(x.reshape(-1, 1, length), (n_fft // 2, n_fft // 2), mode="reflect")
    frames = flat[:, 0].unfold(-1, n_fft, hop)  # (N, frames, n_fft): overlapping slices
    window = torch.hann_window(n_fft, device=x.device)
    spectrum = torch.fft.rfft(frames * window, dim=-1)  # (N, frames, n_fft // 2 + 1)
    return spectrum.transpose(1, 2).reshape(*shape, n_fft // 2 + 1, -1)

# %% [markdown]
# Check it against PyTorch's own version.

# %%
from omni.audio.mel import stft

ours = stft(wav)
reference = torch.stft(wav, 400, 160, window=torch.hann_window(400), return_complex=True)
print(ours.shape, "matches torch.stft:", torch.allclose(ours, reference, atol=1e-4))

# %% [markdown]
# **Expected output**
#
# ```text
# torch.Size([201, 164]) matches torch.stft: True
# ```

# %% [markdown]
# ## 3. The mel scale and the log-mel spectrogram
#
# Our ears hear pitch on a curved scale. The step from 100 to 200 Hz sounds large; 7,100 to 7,200
# Hz sounds tiny. The **mel scale** follows hearing: roughly even below 1,000 Hz and logarithmic
# above. A **mel filterbank** sums the 201 frequency bins into 80 bands, narrow for low pitches and
# wide for high ones. Last, we take the logarithm, because loudness is heard on a log scale too.
#
# Two versions of the mel formula exist. The one from the Hidden Markov Model Toolkit (HTK) is
# 2595 × log10(1 + f / 700). The Slaney one, used by Whisper, is linear below 1,000 Hz (f / 66.7)
# and logarithmic above.
#
# **By hand (HTK):** 700 Hz is 2595 × log10(2) ≈ 781 mels, and 1,000 Hz is about 1,000 mels.

# %% tags=["export=omni/audio/mel.py"]
def hz_to_mel(f, scale="slaney"):
    """Frequency in hertz -> mels ('htk': 2595 log10(1 + f / 700); 'slaney': linear, then log)."""
    f = np.asarray(f, dtype=np.float64)
    if scale == "htk":
        return 2595 * np.log10(1 + f / 700)
    log_part = 15 + np.log(np.maximum(f, 1e-10) / 1000) / (np.log(6.4) / 27)
    return np.where(f >= 1000, log_part, f / (200 / 3))


def mel_to_hz(m, scale="slaney"):
    """The inverse of hz_to_mel."""
    m = np.asarray(m, dtype=np.float64)
    if scale == "htk":
        return 700 * (10 ** (m / 2595) - 1)
    return np.where(m >= 15, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)), m * (200 / 3))


def mel_filterbank(n_mels=80, n_fft=400, sample_rate=16000, scale="slaney"):
    """(n_mels, n_fft // 2 + 1) triangular filters, evenly spaced in mels, each with area 1."""
    freqs = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(0, hz_to_mel(sample_rate / 2, scale), n_mels + 2), scale)
    rising = (freqs[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - freqs[None]) / (edges[2:] - edges[1:-1])[:, None]
    weights = np.maximum(0, np.minimum(rising, falling))
    weights *= (2 / (edges[2:] - edges[:-2]))[:, None]  # wider bands are scaled down
    return torch.tensor(weights, dtype=torch.float32)

# %% [markdown]
# The log-mel spectrogram, with Whisper's exact scaling: power, mel bands, log10, a floor 8 units
# below the loudest value, then a shift and scale so typical values sit near 0 to 1. Whisper also
# drops the last frame, which gives exactly 100 frames per second.

# %% tags=["export=omni/audio/mel.py"]
def log_mel(x, n_mels=80, n_fft=400, hop=160, sample_rate=16000):
    """Waveform (..., samples) -> log-mel spectrogram (..., n_mels, samples // hop), as Whisper."""
    power = stft(x, n_fft, hop)[..., :-1].abs() ** 2
    mel = mel_filterbank(n_mels, n_fft, sample_rate).to(x.device) @ power
    logs = mel.clamp(min=1e-10).log10()
    logs = torch.maximum(logs, logs.amax(dim=(-2, -1), keepdim=True) - 8.0)
    return (logs + 4.0) / 4.0

# %% [markdown]
# Check the hand example, then compute the features of the first clip. A coarse text view shows
# its energy: one row per group of 10 mel bands (low pitches at the bottom), one column per 0.1 s.

# %%
from omni.audio.mel import hz_to_mel, log_mel

print("HTK mels at 700 and 1000 Hz:", hz_to_mel([700, 1000], "htk").round())
features = log_mel(wav)
print(features.shape, f"one frame every {1000 * 160 / 16000:.0f} ms")
coarse = features.reshape(8, 10, -1)[..., : features.shape[-1] // 10 * 10]
coarse = coarse.reshape(8, 10, -1, 10).mean(dim=(1, 3))
for row in coarse.flip(0):
    print("".join(" .:-=+*#"[min(7, max(0, int((v + 0.2) * 8)))] for v in row))

# %% [markdown]
# **Expected output** (the picture depends on the clip)
#
# ```text
# HTK mels at 700 and 1000 Hz: [ 781. 1000.]
# torch.Size([80, 163]) one frame every 10 ms
# ...
# ```

# %% [markdown]
# ## 4. A speech-like task a laptop can learn
#
# Learning real speech takes hundreds of hours of audio and a GPU. With 30 clips, a model can only
# memorize them. So for training on a laptop we invent **tone speech**: each letter is a short tone
# with its own pitch, letters run together, and words are separated by short silences. Durations,
# loudness and phase vary at random, and there is a little noise.
#
# It keeps what makes speech recognition hard: the model must find where each letter starts and
# ends, at a varying speed, without being told. And it can be generated without end, so the model
# truly learns instead of memorizing. This becomes `omni/data/multimodal/audio_text.py`.

# %% tags=["export=omni/data/multimodal/audio_text.py"]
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

# %% [markdown]
# Transcripts become character ids for training. A second synthetic source, **spoken commands**,
# builds words from a list of 10, such as "yes" and "stop"; section 9 uses it. Real audio clips are
# read from a `transcripts.jsonl` file like the bundled one.

# %% tags=["export=omni/data/multimodal/audio_text.py"]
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

# %% [markdown]
# Make one utterance and look at its spectrogram. Each letter is a short horizontal stroke at its
# own height.

# %%
from omni.data.multimodal.audio_text import make_tone_utterance

utterance = make_tone_utterance(7)
print(repr(utterance["text"]), f"{len(utterance['audio']) / 16000:.2f} s")
tones = log_mel(torch.as_tensor(utterance["audio"]))
low = tones[:30]  # the 30 lowest mel bands hold all the tones
for row in low.reshape(10, 3, -1).mean(1).flip(0):
    print("".join(" .:-=+*#"[min(7, max(0, int((v + 0.2) * 8)))] for v in row[::2]))

# %% [markdown]
# **Expected output** (one character per 20 ms; each stroke is a letter)
#
# ```text
# 'mub rd' 1.07 s
# ...
# ```

# %% [markdown]
# ## 5. An audio encoder from scratch
#
# 100 frames per second is too many for a transformer to read. So the encoder starts with
# **strided convolutions**: each one looks at 3 neighboring frames and keeps every second result,
# halving the frame rate. Two of them give 25 frames per second; three give 12.5. Then come
# transformer blocks that see the whole clip (Chapter 13's bidirectional block), with fixed sine
# and cosine position vectors, as in Whisper. This becomes `omni/audio/encoder.py`.

# %% tags=["export=omni/audio/encoder.py"]
import math

import torch
import torch.nn as nn

from omni.vision.vit import ViTBlock


def sinusoids(length, width, device=None):
    """Fixed position vectors: sines and cosines of the position at many wavelengths."""
    inv = torch.exp(-math.log(10000) / (width // 2 - 1) * torch.arange(width // 2, device=device))
    angles = torch.arange(length, device=device)[:, None] * inv[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)

# %% [markdown]
# The encoder: the convolutions, then position vectors, then the transformer blocks. `out_frames`
# says how many vectors come out, which CTC and the language model both need.

# %% tags=["export=omni/audio/encoder.py"]
class AudioEncoder(nn.Module):
    """Log-mel frames (100 per second) -> vectors at 100 / downsample per second."""

    def __init__(self, n_mels=80, width=256, layers=4, heads=4, downsample=4):
        super().__init__()
        self.n_convs = int(math.log2(downsample))
        self.width, self.frame_rate = width, 100 / downsample
        convs = []
        for i in range(self.n_convs):
            convs += [nn.Conv1d(n_mels if i == 0 else width, width, 3, stride=2, padding=1),
                      nn.GELU()]
        self.convs = nn.Sequential(*convs)
        self.blocks = nn.ModuleList(ViTBlock(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def out_frames(self, n):
        """Frames out for n frames in (works on ints and tensors): each convolution halves."""
        for _ in range(self.n_convs):
            n = (n + 1) // 2
        return n

    def forward(self, mel):
        """(B, n_mels, T) -> (B, out_frames(T), width)."""
        x = self.convs(mel).transpose(1, 2)
        x = x + sinusoids(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

# %% [markdown]
# Two seconds of audio: 200 mel frames in, 50 or 25 vectors out.

# %%
from omni.audio.encoder import AudioEncoder

two_seconds = torch.randn(1, 80, 200)
for downsample in (4, 8):
    encoder = AudioEncoder(width=64, layers=1, heads=2, downsample=downsample)
    out = encoder(two_seconds)
    print(f"downsample {downsample}: {tuple(out.shape)}, {encoder.frame_rate} frames per second")

# %% [markdown]
# **Expected output**
#
# ```text
# downsample 4: (1, 50, 64), 25.0 frames per second
# downsample 8: (1, 25, 64), 12.5 frames per second
# ```

# %% [markdown]
# ## 6. Writing down what you hear: CTC
#
# The encoder gives one vector per frame, but the transcript is much shorter, and nobody marked
# which frames belong to which letter. **CTC** solves this. A linear layer predicts, for every
# frame, a character or a special **blank**. Reading the output is easy: take the best class per
# frame, merge repeats, and drop blanks. Training sums the probability of *every* frame-by-frame
# spelling that reads as the right transcript, and pushes it up. PyTorch's `F.ctc_loss` does this
# sum efficiently.
#
# **By hand:** frames `h h _ e _ l l _ l o` read as `h e l l o`. The blank between the two l's is
# what keeps them apart; without it, `l l` merges into one `l`. This becomes `omni/audio/asr.py`.

# %% tags=["export=omni/audio/asr.py"]
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni.audio.encoder import AudioEncoder
from omni.audio.wer import wer
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.multimodal.audio_text import (
    ALPHABET,
    AudioTextBatches,
    batch_features,
    ids_to_text,
)
from omni.train.loop import train


class CTCModel(nn.Module):
    """An audio encoder plus a linear layer over characters, trained with the CTC loss."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder, self.head = encoder, nn.Linear(encoder.width, len(ALPHABET) + 1)

    def forward(self, batch, targets=None):
        """batch {"mel", "mel_lengths"} -> (log-probabilities (B, T, classes), CTC loss or None)."""
        log_probs = self.head(self.encoder(batch["mel"])).log_softmax(-1)
        if targets is None:
            return log_probs, None
        frames = self.encoder.out_frames(batch["mel_lengths"])
        loss = F.ctc_loss(log_probs.transpose(0, 1), targets["ids"], frames, targets["lengths"],
                          zero_infinity=True)
        return log_probs, loss

# %% [markdown]
# Reading the output, the greedy way: the best class per frame, repeats merged, blanks dropped.

# %% tags=["export=omni/audio/asr.py"]
def greedy_decode(log_probs, lengths):
    """Best class per frame, repeats merged, blanks dropped: (B, T, C) -> list of strings."""
    out = []
    for row, n in zip(log_probs.argmax(-1), lengths, strict=True):
        ids = torch.unique_consecutive(row[:n]).tolist()
        out.append(ids_to_text([i for i in ids if i != 0]))
    return out

# %% [markdown]
# How do we score a transcript? The **word error rate (WER)** counts the fewest word edits that
# turn the reference into the output: substitutions, deletions and insertions. Divide by the number
# of reference words. A table of the best costs for every pair of prefixes finds the fewest edits,
# the same way spell checkers do. This becomes `omni/audio/wer.py`.
#
# **By hand:** reference "the cat sat", output "the bat sat down": one substitution (cat → bat)
# and one insertion (down). WER = 2 / 3 ≈ 0.67.

# %% tags=["export=omni/audio/wer.py"]
def edit_counts(ref, hyp):
    """(substitutions, deletions, insertions) of the cheapest way to turn word list ref into hyp."""
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]  # (cost, subs, dels, ins) per prefix
    for i in range(1, len(ref) + 1):
        row = [(i, 0, i, 0)]
        for j in range(1, len(hyp) + 1):
            diag, up, left = prev[j - 1], prev[j], row[j - 1]
            change = ref[i - 1] != hyp[j - 1]
            row.append(min((diag[0] + change, diag[1] + change, diag[2], diag[3]),
                           (up[0] + 1, up[1], up[2] + 1, up[3]),
                           (left[0] + 1, left[1], left[2], left[3] + 1)))
        prev = row
    return prev[-1][1:]


def wer(refs, hyps):
    """Word error rate over a corpus: all edits divided by all reference words."""
    edits = words = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        edits += sum(edit_counts(ref.split(), hyp.split()))
        words += len(ref.split())
    return edits / max(words, 1)

# %% [markdown]
# Check both hand examples.

# %%
import torch.nn.functional as F

from omni.audio.asr import greedy_decode
from omni.audio.wer import edit_counts, wer
from omni.data.multimodal.audio_text import ALPHABET

spelled = "hh_e_ll_lo"  # "_" is the blank
ids = torch.tensor([[0 if c == "_" else ALPHABET.index(c) + 1 for c in spelled]])
frames = F.one_hot(ids, len(ALPHABET) + 1).float()  # a model that is sure of every frame
print("CTC reads", repr(greedy_decode(frames, [len(spelled)])[0]))
print("edits (sub, del, ins):", edit_counts("the cat sat".split(), "the bat sat down".split()),
      f"WER {wer(['the cat sat'], ['the bat sat down']):.2f}")

# %% [markdown]
# **Expected output**
#
# ```text
# CTC reads 'hello'
# edits (sub, del, ins): (1, 0, 1) WER 0.67
# ```

# %% [markdown]
# ## 7. Train speech recognition from scratch
#
# The training loop from Chapter 05 asks for batches; speech batches pad the clips to one length,
# compute the log-mel features, and add the targets. They go into `audio_text.py`.

# %% tags=["export=omni/data/multimodal/audio_text.py"]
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

# %% [markdown]
# Three helpers finish `asr.py`: transcribe a batch, measure word error rate on records, and the
# training function that `omni train asr` runs. It builds a from-scratch encoder at 25 frames per
# second: CTC needs at least one frame per letter, and 12.5 is too few for fast speech.

# %% tags=["export=omni/audio/asr.py"]
@torch.no_grad()
def transcribe(model, waves):
    """Greedy CTC transcripts for a list of waveforms."""
    model.eval()
    device = next(model.parameters()).device
    mel, lengths = batch_features(waves)
    log_probs, _ = model({"mel": mel.to(device), "mel_lengths": lengths.to(device)})
    return greedy_decode(log_probs, model.encoder.out_frames(lengths))


def evaluate_wer(model, records, batch_size=16):
    """(word error rate, [(reference, output), ...]) over records with "audio" and "text"."""
    pairs = []
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        outputs = transcribe(model, [r["audio"] for r in chunk])
        pairs += [(r["text"], out) for r, out in zip(chunk, outputs, strict=True)]
    return wer([r for r, _ in pairs], [h for _, h in pairs]), pairs


def train_asr(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a from-scratch encoder with CTC on data.path; return (model, data, summary)."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    a = cfg.audio
    model = CTCModel(AudioEncoder(a.n_mels, a.width, a.layers, a.heads, downsample=4))
    source = cfg.data.path or "synthetic:tones"
    source = source if source.startswith("synthetic:") else str(cfg.resolve(source))
    data = AudioTextBatches(source, "ctc",
                            seed=cfg.run.seed)
    return model, data, train(model, data, cfg, hooks, run_dir, resume, device)

# %% [markdown]
# Train on tone speech, then score 128 utterances the model never heard. Before training, the
# output is garbage, and the word error rate is about 1.

# %%
from omni.audio.asr import evaluate_wer, train_asr
from omni.core.config import load_config

cfg = load_config("configs/smoke.toml", ["run.out_dir=../../runs"])
if SMOKE:  # a quick run saves apart from the real one
    cfg.train.max_steps, cfg.eval.every_steps, cfg.run.name = 40, 40, "ch14-quick"
start = time.perf_counter()
asr, data, result = train_asr(cfg)
print(f"loss {result['first_loss']:.1f} -> {result['final_loss']:.2f} "
      f"in {time.perf_counter() - start:.0f} s")
error, pairs = evaluate_wer(asr, data.val)
print(f"held-out word error rate: {error:.1%}")
for ref, out in pairs[:3]:
    print(f"  {ref!r:22} -> {out!r}")

# %% [markdown]
# **Expected output** (times vary)
#
# ```text
# step    100 | loss 0.3597 | lr 0.002504 | val_loss 0.2826
# step    200 | loss 0.01569 | lr 0.001078 | val_loss 0.02079
# step    300 | loss 0.002321 | lr 0.0003001 | val_loss 0.002255
# loss 13.5 -> 0.00 in 83 s
# held-out word error rate: 1.1%
#   'bel'                  -> 'bel'
#   'sauj'                 -> 'sauj'
#   'xms'                  -> 'xms'
# ```
#
# In 300 steps the recognizer learned to find letters and words in sound it never heard: about 1
# word in 90 is wrong. Real speech needs the same code, far more data, and a GPU.

# %% [markdown]
# ## 8. Real speech, and a reused encoder
#
# Real speech is far harder than tone speech. The same word sounds different from every speaker,
# sounds blend into each other, and spelling does not follow sound. A from-scratch recognizer needs
# about 100 hours of speech to start working: LibriSpeech's `train-clean-100` set, on a GPU
# (`configs/asr_full.toml`). With our 30 clips, it could only memorize them.
#
# So, like vision, most open models reuse a pretrained audio encoder.
#
# > **♻️ Reused component:** Whisper-base encoder by OpenAI (license Apache-2.0, Hugging Face
# > revision e37978b90ca9). It is a 20-million-parameter transformer trained on 680,000 hours of
# > speech. From-scratch alternative: the encoder from section 5, trained with
# > `configs/asr_full.toml` and saved as `ch14/audio-enc` (`audio.encoder = "scratch:ch14/audio-enc"`).
#
# Whisper's encoder is our design with small differences: two convolutions (the first keeps the
# frame rate, the second halves it, giving 50 frames per second), learned position vectors, and 6
# transformer layers. We write it in plain PyTorch with the published layer names. This becomes
# `omni/audio/reused_whisper.py`.

# %% tags=["export=omni/audio/reused_whisper.py"]
import torch.nn as nn
import torch.nn.functional as F

REPO = "openai/whisper-base"
REVISION = "e37978b90ca9030d5170a5c07aadb050351a65bb"  # a fixed version: reproducible results


class WhisperLayer(nn.Module):
    """Pre-norm transformer layer with Whisper's names (the key projection has no bias)."""

    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.self_attn = nn.ModuleDict({"q_proj": nn.Linear(width, width),
                                        "k_proj": nn.Linear(width, width, bias=False),
                                        "v_proj": nn.Linear(width, width),
                                        "out_proj": nn.Linear(width, width)})
        self.self_attn_layer_norm, self.final_layer_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, x):
        """Attention, then the feed-forward block, each added back to x."""
        B, T, C = x.shape
        h, a = self.self_attn_layer_norm(x), self.self_attn
        q, k, v = (a[n](h).view(B, T, self.heads, -1).transpose(1, 2)
                   for n in ("q_proj", "k_proj", "v_proj"))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, C)
        x = x + a["out_proj"](y)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))

# %% [markdown]
# The encoder, and a loader that reads only the encoder's tensors from the published file.
# Whisper was trained on 30-second windows; shorter clips work, though accuracy is best when they
# are padded to 30 seconds.

# %% tags=["export=omni/audio/reused_whisper.py"]
class WhisperEncoder(nn.Module):
    """Whisper's audio encoder in plain PyTorch: log-mel (B, 80, T) -> (B, T / 2, width)."""

    def __init__(self, n_mels=80, width=512, layers=6, heads=8, hidden=2048, positions=1500):
        super().__init__()
        self.width, self.frame_rate = width, 50.0
        self.conv1 = nn.Conv1d(n_mels, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(positions, width)
        self.layers = nn.ModuleList(WhisperLayer(width, heads, hidden) for _ in range(layers))
        self.layer_norm = nn.LayerNorm(width)

    def out_frames(self, n):
        """Frames out for n frames in: the second convolution halves them."""
        return (n + 1) // 2

    def forward(self, mel):
        """(B, n_mels, T <= 3000) -> (B, out_frames(T), width)."""
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        x = x + self.embed_positions.weight[: x.shape[1]]
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


def load_whisper_encoder(revision=REVISION):
    """Download Whisper-base (about 290 MB, once) and return its encoder with those weights."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(REPO, "model.safetensors", revision=revision)
    encoder = WhisperEncoder()
    with safe_open(path, "pt") as f:
        prefix = "model.encoder."
        state = {k.removeprefix(prefix): f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    encoder.load_state_dict(state)
    return encoder.eval()

# %% [markdown]
# A tiny random version shows the shapes on our first real clip; the tests check that this code
# matches the reference implementation. Set `audio.encoder = "reused:audio_encoder"` to use the real
# weights.

# %%
from omni.audio.reused_whisper import WhisperEncoder

tiny_whisper = WhisperEncoder(width=32, layers=1, heads=2, hidden=64)
print(tiny_whisper(log_mel(wav)[None]).shape, "from", tuple(log_mel(wav)[None].shape))
full_whisper = WhisperEncoder()
print(f"full size: {sum(p.numel() for p in full_whisper.parameters()) / 1e6:.1f}M parameters, "
      f"{full_whisper.frame_rate:.0f} frames per second")

# %% [markdown]
# **Expected output**
#
# ```text
# torch.Size([1, 82, 32]) from (1, 80, 163)
# full size: 20.6M parameters, 50 frames per second
# ```

# %% [markdown]
# ## 9. A language model that listens
#
# Now connect sound to Chapter 13's multimodal model. The **audio connector** mirrors the image
# connector. The encoder gives 25 or 50 vectors per second; **frame stacking** joins neighboring
# vectors so the language model reads 12.5 per second (`audio.frame_rate_hz`). It is the time
# version of pixel shuffle. A projector then maps them to the model's width.
#
# Unlike images, clips differ in length, so the number of audio tokens depends on the clip. A batch
# pads its clips to one length, so all of them get the same number of slots.
#
# One trap: if training pads to "the longest clip in the batch", every clip gets some silence after
# it, but a single clip at answer time gets none. The model learns to use that silence, for example
# to decide when to stop, and then fails alone. The cure, used by Whisper, is a fixed window: pad
# every clip to the same length in training and in use (`audio.window_seconds`; Whisper uses 30).
# This becomes `omni/audio/speech_lm.py`.

# %% tags=["export=omni/audio/speech_lm.py"]
import shutil
from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F

from omni.audio.encoder import AudioEncoder
from omni.audio.wer import wer
from omni.core.device import DEVICE
from omni.core.logging import make_run_dir
from omni.core.seed import seed_everything
from omni.data.multimodal.audio_text import (
    AudioTextBatches,
    batch_features,
    load_audio_records,
    synthetic,
)
from omni.nn.modern.model import ModernConfig, ModernGPT
from omni.train.loop import train
from omni.vision.projector import make_projector
from omni.vision.vlm import (
    MultimodalLM,
    answer,
    initialize,
    load_weights,
    resolve_checkpoint,
    stage_tokenizer,
)

# %% [markdown]
# The connector itself. Frame stacking is a reshape: two neighboring 128-wide vectors become one
# 256-wide vector, so nothing is thrown away before the projector.

# %% tags=["export=omni/audio/speech_lm.py"]
class AudioConnector(nn.Module):
    """Audio encoder, then frame stacking down to frame_rate, then a projector: sound -> vectors."""

    def __init__(self, encoder, d_model, frame_rate=12.5, projector="mlp2"):
        super().__init__()
        self.encoder, self.stack = encoder, max(1, round(encoder.frame_rate / frame_rate))
        self.projector = make_projector(projector, encoder.width * self.stack, d_model)

    def n_tokens_for(self, mel):
        """Tokens that a (padded) batch of log-mel features becomes."""
        return -(-self.encoder.out_frames(mel.shape[-1]) // self.stack)

    def forward(self, mel):
        """(B, n_mels, T) -> (B, n_tokens_for(mel), d_model)."""
        x = self.encoder(mel)
        x = F.pad(x, (0, 0, 0, -x.shape[1] % self.stack))  # pad time to a multiple of stack
        return self.projector(x.reshape(x.shape[0], -1, x.shape[2] * self.stack))

# %% [markdown]
# The builder reads `audio.encoder`: the reused Whisper encoder, a new one, or our own trained
# encoder from a speech recognition checkpoint (`scratch:<folder or artifact>`). Then come the
# language model and Chapter 13's `initialize`, which loads `train.init_from` and freezes parts.

# %% tags=["export=omni/audio/speech_lm.py"]
def build_audio_encoder(a, pretrained=True):
    """The audio encoder that audio.encoder names; pretrained=False skips loading its weights."""
    if a.encoder == "reused:audio_encoder":
        from omni.audio.reused_whisper import WhisperEncoder, load_whisper_encoder
        return load_whisper_encoder() if pretrained else WhisperEncoder()
    encoder = AudioEncoder(a.n_mels, a.width, a.layers, a.heads, downsample=4)
    if pretrained and a.encoder and a.encoder.startswith("scratch:"):  # our own trained encoder
        spec = a.encoder.removeprefix("scratch:")
        load_weights(encoder, resolve_checkpoint(spec if Path(spec).exists() else
                                                 f"artifact:{spec}"), "encoder.")
    return encoder


def build_speech_lm(cfg, tok, pretrained=True):
    """A MultimodalLM with an audio connector; pretrained=False only builds it, for loading."""
    cfg.model.vocab_size = tok.vocab_size
    lm = ModernGPT(ModernConfig.from_config(cfg))
    connector = AudioConnector(build_audio_encoder(cfg.audio, pretrained), cfg.model.d_model,
                               cfg.audio.frame_rate_hz)
    model = MultimodalLM(lm, {"audio": connector}, {"audio": tok.special["<|audio|>"]})
    frozen = ["audio.encoder"] if cfg.audio.freeze_encoder else []
    return initialize(model, cfg, frozen, pretrained)

# %% [markdown]
# Training and scoring. The language model learns to answer `<|audio|>transcribe:` with the words.
# We score it with word error rate, like the recognizer.

# %% tags=["export=omni/audio/speech_lm.py"]
def speech_text(cfg, count=2000):
    """Transcripts from the configured data, for training a tokenizer."""
    path = cfg.data.path or "synthetic:tones"
    records = ([synthetic(path, 10**7 + i) for i in range(count)]
               if path.startswith("synthetic:") else load_audio_records(cfg.resolve(path)))
    return "\n".join(r["text"] for r in records)


def train_speech_lm(cfg, resume=None, hooks=None, device=DEVICE):
    """Train a speech-in language model on data.path; return (model, tok, data, summary)."""
    seed_everything(cfg.run.seed)
    run_dir = make_run_dir(cfg)
    tok = stage_tokenizer(cfg, run_dir, speech_text)
    model = build_speech_lm(cfg, tok)
    source = cfg.data.path or "synthetic:tones"
    source = source if source.startswith("synthetic:") else str(cfg.resolve(source))
    data = AudioTextBatches(source, "lm", tok, model.connectors["audio"].n_tokens_for,
                            cfg.run.seed, cfg.audio.window_seconds)
    summary = train(model, data, cfg, hooks, run_dir, resume, device)
    shutil.copy(run_dir / "tokenizer.json", run_dir / "checkpoints" / "last" / "tokenizer.json")
    return model, tok, data, summary


def speech_wer(model, tok, records, window=0.0):
    """Word error rate of the model's transcripts ("<|audio|>transcribe:") for records."""
    device = next(model.parameters()).device
    outputs = [answer(model, tok, {"audio": batch_features([r["audio"]], window)[0].to(device)},
                      "<|audio|>transcribe:", max_new_tokens=40) for r in records]
    return wer([r["text"] for r in records], outputs), outputs

# %% [markdown]
# Train one, starting from the recognizer we just trained: its encoder already hears letters, so we
# freeze it. Only the connector's projector and a small language model learn. This mirrors the
# real recipe: a strong frozen encoder, a trainable connector, and a language model.
#
# We use **spoken commands**: tone speech built from 10 words such as "yes", "stop" and "left".
# Writing out random letter strings would force a tiny new language model to learn to point at one
# sound after another, which takes far longer than a laptop run. Recognizing words and their order
# is learned in a few hundred steps.

# %%
from omni.audio.speech_lm import speech_wer, train_speech_lm

asr_run = f"../../runs/{cfg.run.name}/checkpoints/last"  # the recognizer trained above
lm_cfg = load_config("configs/smoke.toml", [
    "run.out_dir=../../runs", f"run.name=ch14-speech-lm{'-quick' if SMOKE else ''}",
    "data.path=synthetic:commands", f"audio.encoder=scratch:{Path(asr_run).resolve()}",
    "audio.freeze_encoder=true", f"train.max_steps={30 if SMOKE else 500}"])
start = time.perf_counter()
speech_lm, lm_tok, lm_data, lm_result = train_speech_lm(lm_cfg)
error, outputs = speech_wer(speech_lm, lm_tok, lm_data.val[:32], lm_cfg.audio.window_seconds)
print(f"loss {lm_result['first_loss']:.2f} -> {lm_result['final_loss']:.2f} "
      f"in {time.perf_counter() - start:.0f} s; held-out WER {error:.1%}")
print(repr(lm_data.val[0]["text"]), "->", repr(outputs[0]))

# %% [markdown]
# **Expected output** (times vary)
#
# ```text
# loss 5.68 -> 0.00 in 249 s; held-out WER 0.0%
# 'up' -> 'up'
# ```

# %% [markdown]
# ## 10. Stages and the whole chapter in one command
#
# Two stages wrap what you built: `omni train asr` trains a from-scratch encoder with CTC, and
# `omni train speech-in-sft` trains a speech-in language model. They become
# `omni/train/stages/asr.py` and `omni/train/stages/speech_in_sft.py`.

# %% tags=["export=omni/train/stages/asr.py"]
from omni.audio.asr import train_asr
from omni.core.device import DEVICE


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Speech recognition from scratch: an audio encoder and a character head, trained with CTC."""
    return train_asr(cfg, resume, hooks, device)[2]

# %% [markdown]
# The speech-in stage keeps whatever `audio.encoder`, `audio.freeze_encoder` and `train.freeze` say.

# %% tags=["export=omni/train/stages/speech_in_sft.py"]
from omni.audio.speech_lm import train_speech_lm
from omni.core.device import DEVICE


def run(cfg, resume=None, hooks=None, device=DEVICE):
    """Speech in, text out: the audio connector and the language model learn to transcribe."""
    return train_speech_lm(cfg, resume, hooks, device)[3]

# %% [markdown]
# The function below trains a recognizer from a config and reports its word error rate on held-out
# speech. It goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Train speech recognition from a config and report the held-out word error rate."""
    import argparse

    from omni.audio.asr import evaluate_wer, train_asr
    from omni.core.checkpoint import resolve_resume
    from omni.core.config import load_config
    from omni.core.device import DEVICE

    parser = argparse.ArgumentParser(description="Chapter 14: hearing speech")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--resume", help="a checkpoint folder, or auto: this run's last one")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    model, data, result = train_asr(cfg, resume=resolve_resume(args.resume, cfg),
                                   device=args.device)
    error, _ = evaluate_wer(model, data.val)
    print(f"loss {result['first_loss']:.2f} -> {result['final_loss']:.3f}, "
          f"held-out word error rate {error:.1%}")

# %% [markdown]
# Run it here with the smoke config and fewer steps.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs", "run.name=ch14-summary",
      f"train.max_steps={20 if SMOKE else 150}", "eval.every_steps=1000"])

# %% [markdown]
# **Expected output** (150 steps; the smoke config uses 300)
#
# ```text
# loss 13.51 -> 0.107, held-out word error rate 6.5%
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | The CTC loss is infinite or the output is empty | Fewer frames than letters | Use a higher frame rate (25 per second) or shorter targets; keep `zero_infinity=True` |
# | Features look nothing like Whisper's | Wrong sample rate, or a different mel formula | Resample to 16 kHz; use the Slaney mel scale and Whisper's scaling |
# | The model hears nothing in quiet clips | Volume differs a lot between clips | The log and Whisper's floor handle most of it; normalize very quiet audio |
# | Word error rate above 100% | Many inserted words | Check for repeated output; lower the temperature or use greedy decoding |
# | A speech-in model transcribes, but answers badly | It only ever saw "transcribe" prompts | Add spoken questions and instructions to the training mix |

# %% [markdown]
# ## Scale-up path
#
# - **Your own recognizer:** `omni train asr --config configs/asr_full.toml` on LibriSpeech
#   `train-clean-100` (100 hours, one GPU). Publishes `ch14/audio-enc`.
# - **A strong speech-in model:** `omni train speech-in-sft --config configs/full.toml` with the
#   reused Whisper encoder and Chapter 06's model. Publishes `ch14/speech-in`.
# - **Talk to it:** `omni chat --ckpt <checkpoint> --audio question.wav` sends a recording and
#   prints the answer.

# %% [markdown]
# ## Recap
#
# - Audio is a list of samples; 16,000 per second is standard for speech.
# - The short-time Fourier transform and a mel filterbank give a log-mel spectrogram.
# - Strided convolutions cut 100 frames per second to 25 or 12.5 before a transformer reads them.
# - CTC trains recognition without alignments; greedy decoding merges repeats and drops blanks.
# - An audio connector with frame stacking lets a language model read sound like words.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** find the loudest frequency in a tone from its spectrogram.
# 2. **Core:** add SpecAugment: hide random bands of time and frequency during training.
# 3. **Stretch:** decode CTC output with a beam of hypotheses instead of the single best path.
#
# ## Further reading
#
# - [Modality components](../../docs/resources.md#7-modality-components): audio encoders, codecs,
#   and speech language models.
# - [Multimodal datasets](../../docs/resources.md#10-multimodal-datasets): LibriSpeech, LibriTTS-R
#   and other speech data.
# - [Omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures): how
#   Qwen-Omni and others add hearing.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
