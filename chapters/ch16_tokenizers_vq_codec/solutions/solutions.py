# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 16 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

# %% [markdown]
# ## ch16.e1: the budget
#
# A minute of speech is 6,000 tokens at 12.5 frames per second with 8 codebooks, but 36,000 for a
# 75-frame codec. A language model that writes one token per step would need six times as many
# steps. Predicting all codebooks of a frame at once brings it back to 750 steps a minute.

# %%
def codec_budget(frame_rate, n_codebooks, codebook_size, seconds):
    """(bits per second, tokens for seconds of audio)."""
    bits = n_codebooks * math.log2(codebook_size) * frame_rate
    return bits, round(frame_rate * seconds) * n_codebooks


print(codec_budget(12.5, 8, 1024, 60), codec_budget(75, 8, 1024, 60))

# %% [markdown]
# ## ch16.e2: reviving dead codes
#
# Entries that start far from the data are never the nearest, so their averages never move: they
# stay dead forever. Restarting them on real inputs puts them where the data is. This is what the
# chapter's quantizer does by itself every step, with `dead_below`.

# %%
@torch.no_grad()
def revive(vq, inputs, min_count=0.1):
    """Restart rarely used entries of vq on random rows of inputs (N, dim); return how many."""
    dead = vq.count < min_count
    fresh = inputs[torch.randint(len(inputs), (int(dead.sum()),))]
    vq.codebook[dead], vq.total[dead], vq.count[dead] = fresh, fresh, 1.0
    return int(dead.sum())

# %% [markdown]
# ## ch16.e3: semantic distillation
#
# Cosine similarity ignores length, so the codebook only has to point in the teacher's direction.
# Added to the codec's loss with a small weight, it makes the first codes predictable from meaning,
# which helps a language model plan speech. Bonus 01 trains it with Whisper's encoder as teacher.

# %%
def distillation_loss(first, teacher, projection):
    """1 - mean cosine similarity between projection(first) and teacher features."""
    return 1 - F.cosine_similarity(projection(first), teacher, dim=-1).mean()

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(codec_budget, revive, distillation_loss)
