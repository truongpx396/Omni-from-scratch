# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 02: Text data and tokenization
#
# **In one sentence:** you will build a tokenizer that turns any text into a short list of whole
# numbers, and back again.
#
# **Everyday analogy:** think of text messages. People write "brb" instead of "be right back"
# because they send it so often. A tokenizer invents shortcuts like that for frequent pieces.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Text] --> B[UTF-8 bytes]
#     B --> C[Split into chunks]
#     C --> D[Apply merges]
#     D --> E[Token ids]
#     classDef raw fill:#d9f2d9,stroke:#2e7d32
#     classDef step fill:#dbe9ff,stroke:#1565c0
#     classDef stored fill:#d4f1f1,stroke:#00838f
#     class A raw
#     class B,C,D step
#     class E stored
# ```
#
# A model cannot read letters. It reads **tokens**: small pieces of text, each with an id number.
# You will build a **byte-pair encoding (BPE)** tokenizer, the kind used by most large models.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | turn text into bytes; learn merges by hand; train a fast tokenizer; add special tokens; measure compression |
# | **You need** | Chapter 01 helps but is not required. Basic Python lists and dictionaries. |
# | **Reading time** | about 60 minutes |
# | **Compute** | about 30 seconds on a laptop CPU. No GPU needed. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We use only Python's standard library here. The bundled text sample comes from the FineWeb-Edu
# dataset (open license, see `data/cards/fineweb-edu.md`).

# %%
import json
import time
from pathlib import Path

SAMPLE = Path("../../data/samples/text/fineweb_edu_sample.txt")
sample_text = SAMPLE.read_text(encoding="utf-8")
print(f"sample: {len(sample_text.encode('utf-8')):,} bytes")

# %% [markdown]
# **Expected output**
#
# ```text
# sample: 4,997,930 bytes
# ```

# %% [markdown]
# ## 1. Text is already numbers
#
# Every character has a number called its **code point**. Computers store text as **bytes**,
# numbers from 0 to 255. The common way to do that is called Unicode Transformation Format,
# 8-bit (UTF-8). English letters take one byte each. Accented letters take two.
# Emoji take four.

# %%
word = "héllo 👋"
print("characters:", list(word))
print("code points:", [ord(ch) for ch in word])
print("UTF-8 bytes:", list(word.encode("utf-8")))

# %% [markdown]
# **Expected output**
#
# ```text
# characters: ['h', 'é', 'l', 'l', 'o', ' ', '👋']
# code points: [104, 233, 108, 108, 111, 32, 128075]
# UTF-8 bytes: [104, 195, 169, 108, 108, 111, 32, 240, 159, 145, 139]
# ```
#
# Seven characters became eleven bytes. Bytes are a perfect starting alphabet: only 256 symbols,
# and every possible text can be written with them.

# %% [markdown]
# ## 2. Why not characters, or whole words?
#
# Raw bytes make sequences very long. A model has to look at every token, so long sequences are
# slow. Whole words make sequences short, but a language has millions of words. The model would
# never see most of them.
#
# BPE sits in between. It starts from bytes and repeatedly glues the most frequent neighbors
# together. Common words become one token. Rare words split into a few pieces.

# %% [markdown]
# ## 3. Byte-pair encoding by hand
#
# Take the text "aaabdaaabac". Count every pair of neighbors, then merge the most frequent pair
# into a new symbol. Repeat.
#
# 1. Pairs: aa appears 4 times (aaab twice), ab 2 times, the rest once. Merge aa into Z. The text
#    becomes "ZabdZabac".
# 2. Now Za and ab both appear twice. On a tie we pick the smaller pair, which is ab. Merge it
#    into Y: "ZYdZYac".
# 3. Now the pair Z then Y appears twice. Merge it into X: "XdXac".
#
# Eleven symbols became five, using three new symbols. That is the whole algorithm.

# %% [markdown]
# Two small functions do the work. `get_pairs` counts neighbors. `merge` replaces every
# occurrence of a pair with a new id. These go into the shared library, `omni/tokenizers/bpe.py`.

# %% tags=["export=omni/tokenizers/bpe.py"]
import heapq
import json
import re
from collections import Counter
from itertools import pairwise


def get_pairs(ids, counts=None, weight=1):
    """Count adjacent pairs in a list of ids (optionally adding weight to an existing Counter)."""
    counts = Counter() if counts is None else counts
    for pair in pairwise(ids):
        counts[pair] += weight
    return counts


def merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of `pair`, from left to right, with new_id."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

# %% [markdown]
# Here is the simplest training loop. It recounts every pair after every merge. It is easy to
# read but slow. On a tie it picks the smallest pair, exactly as we did by hand.

# %%
def train_bpe_naive(text, n_merges):
    """Learn n_merges merges by recounting all pairs each time (slow, for teaching)."""
    chunks = Counter(re.findall(SPLIT_PATTERN, text))
    words = [list(chunk.encode("utf-8")) for chunk in chunks]
    freqs = list(chunks.values())
    merges = []
    for _ in range(n_merges):
        counts = Counter()
        for ids, freq in zip(words, freqs, strict=True):
            get_pairs(ids, counts, freq)
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        new_id = 256 + len(merges)
        words = [merge(ids, best, new_id) for ids in words]
        merges.append(best)
    return merges

# %% [markdown]
# It uses `SPLIT_PATTERN`, which section 4 explains. Let us check it on the hand example. Bytes
# 97, 98 and 99 are the letters a, b and c.

# %% [markdown]
# ## 4. Split the text first
#
# Without care, BPE could merge the end of one word with the start of the next, like "e t" in
# "the tree". So we first split text into **chunks**: words, numbers, punctuation and spaces.
# Merges never cross a chunk boundary.
#
# This **regular expression** (a text-matching pattern) follows the one used by OpenAI's
# Generative Pre-trained Transformer 4 (GPT-4). Each word keeps its leading space, so " tree" and
# "tree" become different chunks. Numbers split into groups of at most three digits. Every
# character must land in some chunk, or it would vanish. That is why underscores get their own
# rule: they count as word characters, but they are not letters.

# %% tags=["export=omni/tokenizers/bpe.py"]
SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""

# %% [markdown]
# Try it on a sentence, then run the naive trainer on the hand example from section 3.

# %%
print(re.findall(SPLIT_PATTERN, "Hello world, it's 2026! Price: 12345.67"))
print(train_bpe_naive("aaabdaaabac", 3))

# %% [markdown]
# **Expected output**
#
# ```text
# ['Hello', ' world', ',', ' it', "'s", ' 202', '6', '!', ' Price', ':', ' 123', '45', '.', '67']
# [(97, 97), (97, 98), (256, 257)]
# ```
#
# Numbers split into groups of at most three digits, so " 2026" became " 202" and "6". The merges
# are aa (new id 256), ab (id 257), then 256 + 257. Exactly your paper result.

# %% [markdown]
# ## 5. The efficient version
#
# The naive loop recounts everything after each merge. But a merge only changes the words that
# contain that pair. The fast version keeps three things up to date:
#
# - the count of every pair;
# - for every pair, which words contain it;
# - a **heap**, a structure that always hands back the largest count quickly.
#
# After each merge it fixes only the affected words. Old heap entries are skipped when their count
# is out of date.

# %% tags=["export=omni/tokenizers/bpe.py"]
def train_bpe(text, n_merges, pattern=None):
    """Learn n_merges merges fast: update only the words that contain the merged pair."""
    chunks = Counter(re.findall(pattern or SPLIT_PATTERN, text))
    words = [list(chunk.encode("utf-8")) for chunk in chunks]
    freqs = list(chunks.values())
    counts, where = Counter(), {}
    for w, ids in enumerate(words):
        for pair in pairwise(ids):
            counts[pair] += freqs[w]
            where.setdefault(pair, set()).add(w)
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)
    merges = []
    while len(merges) < n_merges and heap:
        neg, best = heapq.heappop(heap)
        if counts.get(best, 0) != -neg or -neg <= 0:
            continue  # an out-of-date entry
        new_id, touched = 256 + len(merges), set()
        for w in where.pop(best, ()):
            old = words[w]
            for pair in pairwise(old):
                counts[pair] -= freqs[w]
                touched.add(pair)
            words[w] = merge(old, best, new_id)
            for pair in pairwise(words[w]):
                counts[pair] += freqs[w]
                where.setdefault(pair, set()).add(w)
                touched.add(pair)
        for pair in touched:
            if counts[pair] > 0:
                heapq.heappush(heap, (-counts[pair], pair))
        merges.append(best)
    return merges

# %% [markdown]
# Same answer, much faster? Train both on the first 100 kB of the sample and compare.

# %%
small = sample_text[:100_000]
start = time.perf_counter()
slow = train_bpe_naive(small, 200)
t_naive = time.perf_counter() - start
start = time.perf_counter()
fast = train_bpe(small, 200)
t_fast = time.perf_counter() - start
print(f"same merges: {slow == fast}")
print(f"naive: {t_naive:.2f} s   fast: {t_fast:.3f} s   speed-up: {t_naive / t_fast:.0f}x")

# %% [markdown]
# **Expected output** (measured on an Apple Silicon laptop; your timings will differ)
#
# ```text
# same merges: True
# naive: 1.04 s   fast: 0.083 s   speed-up: 13x
# ```
#
# The gap grows with the number of merges. Real tokenizers learn tens of thousands of merges.

# %% [markdown]
# ## 6. Special tokens
#
# Some tokens are not text at all. They are signals:
#
# - `<|bos|>` and `<|eos|>` mark the beginning and end of a sequence.
# - `<|im_start|>` and `<|im_end|>` wrap each message in a chat (Chapter 11).
# - `<|image|>`, `<|audio|>` and `<|video|>` mark where other inputs go (Chapters 13 to 15).
#
# We reserve them now, so every later chapter shares the same ids. They are never split, and the
# merges never touch them.

# %% tags=["export=omni/tokenizers/bpe.py"]
SPECIAL_TOKENS = [
    "<|bos|>", "<|eos|>", "<|pad|>", "<|im_start|>", "<|im_end|>",
    "<|image|>", "<|audio|>", "<|video|>",
]

# %% [markdown]
# ## 7. The tokenizer
#
# The class below ties it together. Ids 0 to 255 are raw bytes. The next ids are the merges, in
# the order they were learned. The special tokens come last.
#
# To encode a chunk, we keep applying the merge that was learned earliest, until none applies. We
# remember each chunk's result, because the same words appear again and again.

# %% tags=["export=omni/tokenizers/bpe.py"]
class BPETokenizer:
    """Byte-level BPE: ids 0-255 are bytes, then merges, then special tokens."""

    def __init__(self, merges=(), special_tokens=SPECIAL_TOKENS, pattern=SPLIT_PATTERN):
        self.merges = [tuple(p) for p in merges]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.special = {tok: len(self.vocab) + i for i, tok in enumerate(special_tokens)}
        self.pattern = pattern
        self._special_re = re.compile("(" + "|".join(map(re.escape, special_tokens)) + ")")
        self._cache = {}

    @property
    def vocab_size(self):
        """Bytes + merges + special tokens."""
        return len(self.vocab) + len(self.special)

    def _encode_chunk(self, chunk):
        """Apply the earliest-learned merge again and again until none applies."""
        if chunk not in self._cache:
            ids = list(chunk.encode("utf-8"))
            while len(ids) > 1:
                pair = min(pairwise(ids), key=lambda p: self.ranks.get(p, float("inf")))
                if pair not in self.ranks:
                    break
                ids = merge(ids, pair, self.ranks[pair])
            self._cache[chunk] = ids
        return self._cache[chunk]

# %% [markdown]
# Encoding first cuts the text at special tokens. Every other piece is split into chunks and
# merged. Decoding joins the bytes back together.

# %% tags=["export=omni/tokenizers/bpe.py"]
def encode(self, text):
    """Text -> list of token ids. Special tokens in the text become their own ids."""
    ids = []
    for part in self._special_re.split(text):
        if part in self.special:
            ids.append(self.special[part])
        elif part:
            for chunk in re.findall(self.pattern, part):
                ids.extend(self._encode_chunk(chunk))
    return ids


def decode(self, ids):
    """List of token ids -> text. Invalid bytes and unknown ids become the replacement "�"."""
    names = {i: tok.encode("utf-8") for tok, i in self.special.items()}
    unknown = "\ufffd".encode("utf-8")
    raw = b"".join(names.get(i) or (self.vocab[i] if i < len(self.vocab) else unknown) for i in ids)
    return raw.decode("utf-8", errors="replace")


BPETokenizer.encode = encode
BPETokenizer.decode = decode

# %% [markdown]
# Finally: training, saving and loading. The file stores only the merges, the special tokens and
# the split pattern. Everything else can be rebuilt from those.

# %% tags=["export=omni/tokenizers/bpe.py"]
def train(cls, text, vocab_size, special_tokens=SPECIAL_TOKENS):
    """Train a tokenizer with up to vocab_size ids (fewer if the text runs out of pairs)."""
    n_merges = vocab_size - 256 - len(special_tokens)
    plain = re.sub("|".join(map(re.escape, special_tokens)), " ", text)
    return cls(train_bpe(plain, n_merges), special_tokens)


def save(self, path):
    """Write the tokenizer to a JSON file."""
    data = {"version": 1, "pattern": self.pattern, "merges": self.merges,
            "special_tokens": list(self.special)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load(cls, path):
    """Read a tokenizer from a JSON file written by save()."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return cls(data["merges"], data["special_tokens"], data["pattern"])


BPETokenizer.train = classmethod(train)
BPETokenizer.save = save
BPETokenizer.load = classmethod(load)

# %% [markdown]
# Train a small tokenizer on 200 kB of the sample, then check that encoding and decoding give back
# the exact text, special tokens included.

# %%
from omni.tokenizers.bpe import BPETokenizer  # the library copy

tok = BPETokenizer.train(sample_text[:200_000], vocab_size=1024)
text = "Photosynthesis turns sunlight into sugar.<|eos|>"
ids = tok.encode(text)
print("ids:", ids)
print("pieces:", [tok.decode([i]) for i in ids])
print("round trip:", tok.decode(ids) == text)

# %% [markdown]
# **Expected output**
#
# ```text
# ids: [80, 104, 319, 363, 121, 403, 879, 272, 256, 1008, 115, 381, 110, 108, 588, 765, 381, 103, 292, 46, 1017]
# pieces: ['P', 'h', 'ot', 'os', 'y', 'nt', 'hes', 'is', ' t', 'urn', 's', ' su', 'n', 'l', 'ight', ' into', ' su', 'g', 'ar', '.', '<|eos|>']
# round trip: True
# ```
#
# The common word " into" became a single token. The rarer word "Photosynthesis" split into eight
# small pieces. That is the trade-off BPE makes: frequent text gets short, rare text gets long.

# %% [markdown]
# ## 8. Measuring compression
#
# A good tokenizer uses few tokens for the same text. We measure **bytes per token**: how many bytes
# of text one token covers on average. Raw bytes give exactly 1.0. Let us see how vocabulary size
# changes it, using text the tokenizer did not train on.

# %%
train_part, test_part = sample_text[:400_000], sample_text[-100_000:]
n_bytes = len(test_part.encode("utf-8"))
for size in [512, 1024, 2048, 4096]:
    t = BPETokenizer.train(train_part, vocab_size=size)
    print(f"vocab {size:5d}: {n_bytes / len(t.encode(test_part)):.2f} bytes per token")

# %% [markdown]
# **Expected output**
#
# ```text
# vocab   512: 2.01 bytes per token
# vocab  1024: 2.47 bytes per token
# vocab  2048: 2.89 bytes per token
# vocab  4096: 3.30 bytes per token
# ```
#
# Each doubling helps, but less and less. Bigger vocabularies also make the model's first and last
# layers bigger. Most large models choose between 32,000 and 200,000 tokens.
#
# **Languages matter too.** This tokenizer learned from English. Watch what happens with French and
# Chinese text of similar meaning.

# %%
for sentence in ["The cat sleeps on the warm windowsill.",
                 "Le chat dort sur le rebord chaud de la fenêtre.",
                 "猫睡在温暖的窗台上。"]:
    n = len(sentence.encode("utf-8"))
    print(f"{n / len(t.encode(sentence)):.2f} bytes per token: {sentence}")

# %% [markdown]
# **Expected output**
#
# ```text
# 3.17 bytes per token: The cat sleeps on the warm windowsill.
# 2.18 bytes per token: Le chat dort sur le rebord chaud de la fenêtre.
# 1.00 bytes per token: 猫睡在温暖的窗台上。
# ```
#
# Chinese gets no merges at all here. Each character takes three bytes, so it costs three tokens.
# A multilingual model needs multilingual training text for its tokenizer. Bonus 02 explores this.

# %% [markdown]
# ## 9. The whole chapter in one command
#
# The function below trains a tokenizer at the size in a config file, saves it, and reports its
# compression. It goes into `summary.py`. The command `omni tok-train --config ...` does the same.

# %% tags=["summary"]
def main(argv=None):
    """Train a BPE tokenizer from a config file, save it, and report compression."""
    import argparse

    from omni.core.config import load_config
    from omni.core.logging import make_run_dir
    from omni.tokenizers.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Chapter 02: text data and tokenization")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    raw = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes]
    text = raw.decode("utf-8", errors="ignore")
    tok = BPETokenizer.train(text, vocab_size=cfg.model.vocab_size)
    out = make_run_dir(cfg) / "tokenizer.json"
    tok.save(out)
    held_out = text[-50_000:]
    ok = tok.decode(tok.encode(held_out)) == held_out
    ratio = len(held_out.encode("utf-8")) / len(tok.encode(held_out))
    print(f"trained {len(tok.merges)} merges on {len(raw):,} bytes -> {out}")
    print(f"round trip: {ok}   bytes per token: {ratio:.2f}")

# %% [markdown]
# Run it here with the smoke config. It writes into `runs/`, which git ignores.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs"])

# %% [markdown]
# **Expected output**
#
# ```text
# trained 3832 merges on 1,000,000 bytes -> ../../runs/ch02-smoke/tokenizer.json
# round trip: True   bytes per token: 3.29
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Decoded text has strange "�" characters | A token boundary split a multi-byte character, and you decoded pieces one at a time | Decode the whole list at once |
# | A special token is split into pieces | It was encoded as normal text | Cut the text at special tokens before chunking |
# | Training takes hours | Recounting every pair after each merge | Update counts incrementally, as in section 5 |
# | Two runs give different merges | Ties broken by dictionary order | Break ties explicitly, for example by the smallest pair |
# | Non-English text uses far more tokens | The training text was English only | Train the tokenizer on a mix of languages |

# %% [markdown]
# ## Scale-up path
#
# - **At 10× the text:** pure Python training slows down. Train on a sample of a few gigabytes;
#   that is enough for good merges.
# - **At 100× the vocabulary:** real systems use a compiled tokenizer, for example in Rust. The
#   algorithm stays the same.
# - **For many languages:** balance the training mix so no language is starved of merges.

# %% [markdown]
# ## Recap
#
# - Models read token ids, not letters.
# - Byte-pair encoding starts from bytes and merges the most frequent neighbors again and again.
# - Splitting text into chunks first keeps merges inside words.
# - Updating only the affected words makes training much faster, and the gap grows with size.
# - Bigger vocabularies compress better, but only for languages the tokenizer has seen.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** count how many tokens each word of a sentence uses.
# 2. **Core:** add a new special token without breaking any existing ids.
# 3. **Stretch:** measure how often the tokenizer has to fall back to single bytes.
#
# ## Further reading
#
# - [Courses and books](../../docs/resources.md#1-courses-books-playbooks): Chapter 2 of *Build a
#   Large Language Model (From Scratch)*, and the CS336 tokenization lecture.
# - [Minimal codebases](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line):
#   Karpathy's minbpe, which inspired this chapter.
# - [Tokenizers and pretraining data](../../docs/resources.md#5-tokenizers-and-pretraining-data):
#   tiktoken, SentencePiece and the FineWeb datasets.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
