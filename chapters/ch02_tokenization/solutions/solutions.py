# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 02 solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the tokenizer and the checks from the exercises file.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

from omni.tokenizers.bpe import BPETokenizer  # noqa: E402

# %% [markdown]
# ## ch02.e1: tokens per word
#
# Mid-sentence words carry a leading space, and " the" is a different chunk from "the". So we
# encode each word with its space. Short common words take one token; rare long words take more.

# %%
def tokens_per_word(tokenizer, sentence):
    """Return [(word, number_of_tokens), ...] for each space-separated word."""
    return [(word, len(tokenizer.encode(" " + word))) for word in sentence.split()]

# %% [markdown]
# ## ch02.e2: add a special token
#
# Special tokens come after all merges. Keeping the merges and appending the new name to the end of
# the list keeps every old id. Putting it anywhere else would shift ids, and break saved models.

# %%
def add_special_token(tokenizer, name):
    """Return a new BPETokenizer with `name` added after the existing special tokens."""
    return BPETokenizer(tokenizer.merges, list(tokenizer.special) + [name], tokenizer.pattern)

# %% [markdown]
# ## ch02.e3: byte fallback rate
#
# Ids below 256 are raw bytes, so they mean no merge applied. English text, which the tokenizer
# learned from, falls back rarely. Chinese text falls back on almost every byte.

# %%
def byte_fallback_rate(tokenizer, text):
    """Fraction of token ids in encode(text) that are raw bytes (id < 256)."""
    ids = tokenizer.encode(text)
    return sum(i < 256 for i in ids) / len(ids)

# %% [markdown]
# Run the same checks the exercises use.

# %%
if __name__ == "__main__":
    run_checks(tokens_per_word, add_special_token, byte_fallback_rate)
