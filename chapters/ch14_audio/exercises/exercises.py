# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 14 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: the audio tools from the chapter.

# %%
import math

import torch

from omni.audio.mel import log_mel, stft  # noqa: F401
from omni.data.multimodal.audio_text import TONE_HZ

# %% [markdown]
# ## Exercise ch14.e1 (warm-up): find the pitch
#
# Use `stft` to find the strongest frequency of a sound. Average the magnitude of each frequency
# bin over all frames, take the strongest bin, and convert it to hertz: bin k is at
# k × sample_rate / n_fft.

# %%
def peak_frequency(wave, sample_rate=16000, n_fft=400):
    """The frequency (Hz) of the strongest STFT bin, averaged over all frames."""
    raise NotImplementedError("TODO: stft(...).abs(), mean over frames, argmax, then to hertz")

# %% [markdown]
# ## Exercise ch14.e2 (core): SpecAugment
#
# **SpecAugment** hides random stripes of the spectrogram during training, so the model cannot rely
# on any single moment or frequency band. Return a copy of `mel` (n_mels, T) where `n_time` random
# stripes of up to `max_time` frames and `n_freq` random stripes of up to `max_freq` bands are set
# to the spectrogram's mean value. Use `generator` for every random number.

# %%
def spec_augment(mel, n_time=2, max_time=10, n_freq=2, max_freq=8, generator=None):
    """A copy of mel (n_mels, T) with random time and frequency stripes set to its mean."""
    raise NotImplementedError("TODO: pick widths and starts with torch.randint, then fill")

# %% [markdown]
# ## Exercise ch14.e3 (stretch): CTC beam search
#
# Greedy decoding keeps only the single best class per frame. But many frame paths read as the same
# text, and their probabilities add up. **Prefix beam search** keeps the `beam` most likely texts so
# far; for each, it tracks the probability of ending in a blank and in a non-blank. Return the most
# likely text for log-probabilities of shape (T, classes), class 0 being the blank.

# %%
def beam_decode(log_probs, alphabet, beam=8):
    """Most likely text under CTC for (T, classes) log-probabilities, by prefix beam search."""
    raise NotImplementedError("TODO: track (p_blank, p_not_blank) per prefix, frame by frame")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        t = torch.arange(16000) / 16000
        tones = [440.0, TONE_HZ["m"], 1000.0]
        results["e1"] = all(abs(e1(torch.sin(2 * math.pi * f * t)) - f) <= 20 for f in tones)
    except NotImplementedError:
        results["e1"] = None
    try:
        mel = torch.randn(80, 200)
        out = e2(mel, generator=torch.Generator().manual_seed(0))
        again = e2(mel, generator=torch.Generator().manual_seed(0))
        filled = (out == mel.mean()).float()
        results["e2"] = (out.shape == mel.shape and torch.equal(out, again)
                         and not torch.equal(out, mel) and 0 < filled.mean() < 0.4)
    except NotImplementedError:
        results["e2"] = None
    try:
        probs = torch.tensor([[0.6, 0.4], [0.6, 0.4]])  # blank or "a", twice
        greedy_text = ""  # the single best path is blank, blank
        results["e3"] = (e3(probs.log(), "a") == "a" != greedy_text
                         and e3(torch.tensor([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9]]).log(), "a")
                         == "aa")
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(peak_frequency, spec_augment, beam_decode)
