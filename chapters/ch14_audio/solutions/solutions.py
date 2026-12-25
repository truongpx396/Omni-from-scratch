# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 14 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.audio.mel import stft  # noqa: E402

# %% [markdown]
# ## ch14.e1: the pitch
#
# Bins are 16,000 / 400 = 40 Hz apart, so the answer is right to within 20 Hz. Finer pitch needs a
# longer window, which blurs timing: the basic trade-off of every spectrogram.

# %%
def peak_frequency(wave, sample_rate=16000, n_fft=400):
    """The frequency (Hz) of the strongest STFT bin, averaged over all frames."""
    strength = stft(wave, n_fft).abs().mean(dim=-1)
    return int(strength.argmax()) * sample_rate / n_fft


t = torch.arange(16000) / 16000
print(peak_frequency(torch.sin(2 * math.pi * 440 * t)), "Hz for a 440 Hz tone")

# %% [markdown]
# ## ch14.e2: SpecAugment
#
# Filling with the mean keeps the overall level, so the model sees "missing" rather than "silent".
# SpecAugment is one of the cheapest ways to reduce overfitting in speech recognition. Apply it
# only to training batches, never to evaluation.

# %%
def spec_augment(mel, n_time=2, max_time=10, n_freq=2, max_freq=8, generator=None):
    """A copy of mel (n_mels, T) with random time and frequency stripes set to its mean."""
    out, fill = mel.clone(), mel.mean()
    n_mels, frames = mel.shape
    for count, limit, size, axis in [(n_time, max_time, frames, 1), (n_freq, max_freq, n_mels, 0)]:
        for _ in range(count):
            width = int(torch.randint(0, limit + 1, (1,), generator=generator))
            start = int(torch.randint(0, max(1, size - width), (1,), generator=generator))
            if axis == 1:
                out[:, start:start + width] = fill
            else:
                out[start:start + width] = fill
    return out

# %% [markdown]
# ## ch14.e3: prefix beam search
#
# For two frames with p(blank) = 0.6 and p(a) = 0.4, greedy picks blank-blank, the empty text, with
# probability 0.36. But "a" can be spelled three ways (a-blank, blank-a, a-a): 0.16 + 0.24 + 0.24 =
# 0.64. Beam search adds these up and finds it. With a language model added to the scores, this is
# how strong recognizers decode.

# %%
def beam_decode(log_probs, alphabet, beam=8):
    """Most likely text under CTC for (T, classes) log-probabilities, by prefix beam search."""
    probs = log_probs.exp().tolist()
    beams = {(): (1.0, 0.0)}  # prefix -> (p ending in blank, p ending in a character)
    for frame in probs:
        nxt = defaultdict(lambda: [0.0, 0.0])
        for prefix, (p_b, p_nb) in beams.items():
            nxt[prefix][0] += (p_b + p_nb) * frame[0]  # a blank keeps the prefix
            for c in range(1, len(frame)):
                if prefix and prefix[-1] == c:
                    nxt[prefix][1] += p_nb * frame[c]  # a repeat without blank merges
                    nxt[prefix + (c,)][1] += p_b * frame[c]  # after a blank, it is a new letter
                else:
                    nxt[prefix + (c,)][1] += (p_b + p_nb) * frame[c]
        beams = dict(sorted(nxt.items(), key=lambda kv: -sum(kv[1]))[:beam])
    best = max(beams, key=lambda p: sum(beams[p]))
    return "".join(alphabet[c - 1] for c in best)


print(repr(beam_decode(torch.tensor([[0.6, 0.4], [0.6, 0.4]]).log(), "a")))

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(peak_frequency, spec_augment, beam_decode)
