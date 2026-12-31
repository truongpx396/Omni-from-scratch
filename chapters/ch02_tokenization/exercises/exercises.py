# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Chapter 02 exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.

# %% [markdown]
# Setup: a small tokenizer trained on the start of the bundled sample.

# %%
from omni.core.paths import REPO_ROOT
from omni.tokenizers.bpe import SPECIAL_TOKENS, BPETokenizer

SAMPLE = REPO_ROOT / "data/samples/text/fineweb_edu_sample.txt"
tok = BPETokenizer.train(SAMPLE.read_text(encoding="utf-8")[:200_000], vocab_size=1024)

# %% [markdown]
# ## Exercise ch02.e1 (warm-up): tokens per word
#
# Split a sentence on spaces. For each word, count how many tokens it uses. Return a list of
# (word, count) pairs. Encode each word with a leading space, the way it appears mid-sentence.

# %%
def tokens_per_word(tokenizer, sentence):
    """Return [(word, number_of_tokens), ...] for each space-separated word."""
    raise NotImplementedError("TODO: encode ' ' + word for each word")

# %% [markdown]
# ## Exercise ch02.e2 (core): add a special token safely
#
# A later chapter needs a new marker, `<|tool|>`. Build a new tokenizer that has it, without
# changing the id of any existing token. Hint: new special tokens must go at the end.

# %%
def add_special_token(tokenizer, name):
    """Return a new BPETokenizer with `name` added after the existing special tokens."""
    raise NotImplementedError("TODO: reuse the merges; extend the special token list")

# %% [markdown]
# ## Exercise ch02.e3 (stretch): how often do we fall back to bytes?
#
# Encode a text and return the fraction of tokens that are single raw bytes (ids below 256). A
# high fraction means the tokenizer has not learned this kind of text.

# %%
def byte_fallback_rate(tokenizer, text):
    """Fraction of token ids in encode(text) that are raw bytes (id < 256)."""
    raise NotImplementedError("TODO: encode, then count ids below 256")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    results = {}
    try:
        got = e1(tok, "the photosynthesis process")
        results["e1"] = got == [(w, len(tok.encode(" " + w))) for w in ["the", "photosynthesis",
                                                                          "process"]]
    except NotImplementedError:
        results["e1"] = None
    try:
        new = e2(tok, "<|tool|>")
        same_ids = all(new.special[s] == tok.special[s] for s in SPECIAL_TOKENS)
        results["e2"] = same_ids and new.encode("<|tool|>") == [tok.vocab_size]
    except NotImplementedError:
        results["e2"] = None
    try:
        english = e3(tok, "The students read the book in the library.")
        chinese = e3(tok, "学生们在图书馆里读书。")
        results["e3"] = 0 <= english < chinese <= 1
    except NotImplementedError:
        results["e3"] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(tokens_per_word, add_special_token, byte_fallback_rate)
