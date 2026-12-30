# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 07: Data at scale
#
# **In one sentence:** you will turn raw web text into a clean, deduplicated, well-mixed training
# set, and know exactly what you removed and why.
#
# **Everyday analogy:** think of cooking with market produce. You throw out the rotten pieces, you
# do not cook the same vegetable twice by accident, and you balance the plate.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Raw documents] --> B[Quality filters]
#     B --> C[Exact dedup]
#     C --> D[Near dedup]
#     D --> E[Decontaminate]
#     E --> F[Mix sources]
#     F --> G[Pack and shard]
#     classDef raw fill:#d9f2d9,stroke:#2e7d32
#     classDef step fill:#dbe9ff,stroke:#1565c0
#     classDef stored fill:#d4f1f1,stroke:#00838f
#     class A raw
#     class B,C,D,E,F step
#     class G stored
# ```
#
# Data matters as much as the model. A cleaner dataset of the same size often trains a better
# model than any architecture change in Chapter 06. Every step below is a small, testable
# function.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | read documents as a stream; filter low-quality text; remove exact and near duplicates; remove test-set overlap; mix sources; pack and shard tokens |
# | **You need** | Chapter 02 (tokenizer) and Chapter 05 (token shards) |
# | **Reading time** | about 75 minutes |
# | **Compute** | about 1 minute on a laptop CPU |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We work on the bundled FineWeb-Edu sample, plus a few broken documents we add on purpose, so
# every filter has something to catch.

# %%
import time
from collections import Counter
from pathlib import Path

import torch

SAMPLE = Path("../../data/samples/text/fineweb_edu_sample.txt")
torch.manual_seed(0)

# %% [markdown]
# ## 1. Know your sources
#
# Before you use a dataset, read its **dataset card**: where the text comes from, its license, its
# size, and what was already done to it. Every dataset in this curriculum has one in `data/cards/`.

# %%
card = Path("../../data/cards/fineweb-edu.md").read_text(encoding="utf-8")
print("\n".join(line for line in card.splitlines()[1:12] if "=" in line))

# %% [markdown]
# **Expected output**
#
# ```text
# id = "fineweb-edu"
# modality = ["text"]
# source_url = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
# license = "ODC-By-1.0"
# noncommercial = false
# gated = false
# alternative = ""
# size = { items = 1_300_000_000, bytes = 0, tokens = 1_300_000_000_000 }
# languages = ["en"]
# smoke_sample = "data/samples/text/fineweb_edu_sample.txt"
# processing = ["first documents of the sample-10BT config", "one <|eos|> line between documents"]
# ```
#
# The license is open with attribution, so we may train on it and share the result. A card marked
# `noncommercial = true` could never become a default dataset here.

# %% [markdown]
# ## 2. Read documents as a stream
#
# Real datasets do not fit in memory. So we read one document at a time and never hold the whole
# file. A Python **generator** does this: it hands out items one by one. This cell becomes
# `omni/data/pipeline/download.py`.

# %% tags=["export=omni/data/pipeline/download.py"]
from pathlib import Path


def iter_text_documents(path, separator="<|eos|>"):
    """Yield documents from a text file, where a line holding only `separator` ends a document."""
    lines = []
    with open(Path(path), encoding="utf-8") as f:
        for line in f:
            if line.strip() == separator:
                if lines:
                    yield "".join(lines).strip()
                lines = []
            else:
                lines.append(line)
    if lines:
        yield "".join(lines).strip()


def iter_parquet_documents(paths, column="text", batch_size=1000):
    """Yield documents from the `column` of one or more Parquet files, batch by batch."""
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=[column], batch_size=batch_size):
            yield from batch.column(column).to_pylist()

# %% [markdown]
# Read the sample, then add some deliberately bad documents: exact copies, a near-copy, spam, a
# fragment, and a leaked test question.

# %%
from omni.data.pipeline.download import iter_text_documents

docs = list(iter_text_documents(SAMPLE))
question = ("Which planet in our solar system has the largest number of known moons orbiting it "
            "today, and how many have been confirmed so far?")
junk = [
    docs[0], docs[1],                                  # exact copies
    docs[2].replace("the", "THE", 3) + " Thanks for reading.",  # a near-copy
    "\n".join(["CLICK HERE to win a FREE prize now!!!"] * 15),  # spam
    "Page 3 of 7",                                     # a fragment
    "Practice quiz. " + question + " " + docs[5][:2000],  # a leaked test question
]
raw = docs + junk
print(f"{len(docs)} real documents + {len(junk)} bad ones = {len(raw)}")

# %% [markdown]
# **Expected output**
#
# ```text
# 1023 real documents + 6 bad ones = 1029
# ```

# %% [markdown]
# ## 3. Quality filters
#
# Simple rules catch most junk. They come from published pipelines such as Gopher and C4. Each rule
# has a plain reason:
#
# - **too few or too many words:** fragments and dumps;
# - **odd average word length:** tables of numbers, or gibberish;
# - **many symbol-only words:** spam and markup;
# - **many lines ending in "..." :** truncated previews;
# - **many repeated lines, or one phrase repeated:** boilerplate;
# - **few words with letters:** lists of numbers or codes.
#
# The function returns the first rule a document breaks, or None if it passes. Knowing the reason
# matters: it tells you whether a rule is too strict. This cell becomes `filters.py`.

# %% tags=["export=omni/data/pipeline/filters.py"]
from collections import Counter
from itertools import pairwise

DEFAULT_RULES = {
    "min_words": 50, "max_words": 100_000, "min_mean_word_len": 3.0, "max_mean_word_len": 10.0,
    "max_symbol_ratio": 0.1, "max_ellipsis_lines": 0.3, "max_dup_line_fraction": 0.3,
    "max_top_bigram_fraction": 0.2, "min_alpha_fraction": 0.8,
}


def quality_reason(doc, rules=DEFAULT_RULES):
    """Return the name of the first rule `doc` breaks, or None if it passes every rule."""
    words = doc.split()
    if len(words) < rules["min_words"]:
        return "min_words"
    if len(words) > rules["max_words"]:
        return "max_words"
    symbol_words = sum(not any(ch.isalnum() for ch in w) for w in words)
    if symbol_words / len(words) > rules["max_symbol_ratio"]:
        return "max_symbol_ratio"
    mean_len = sum(map(len, words)) / len(words)
    if not rules["min_mean_word_len"] <= mean_len <= rules["max_mean_word_len"]:
        return "mean_word_len"
    lines = [ln.strip() for ln in doc.splitlines() if ln.strip()]
    if sum(ln.endswith(("...", "…")) for ln in lines) / len(lines) > rules["max_ellipsis_lines"]:
        return "max_ellipsis_lines"
    if 1 - len(set(lines)) / len(lines) > rules["max_dup_line_fraction"]:
        return "max_dup_line_fraction"
    bigrams = Counter(pairwise(words))
    if max(bigrams.values(), default=0) / max(1, len(words) - 1) > rules["max_top_bigram_fraction"]:
        return "max_top_bigram_fraction"
    if sum(any(ch.isalpha() for ch in w) for w in words) / len(words) < rules["min_alpha_fraction"]:
        return "min_alpha_fraction"
    return None

# %% [markdown]
# Run the filters on every document and count the reasons.

# %%
from omni.data.pipeline.filters import quality_reason

reasons = Counter(quality_reason(d) for d in raw)
print(reasons.most_common())

# %% [markdown]
# **Expected output**
#
# ```text
# [(None, 1015), ('max_ellipsis_lines', 8), ('max_symbol_ratio', 3), ('min_alpha_fraction', 1),
#  ('max_dup_line_fraction', 1), ('min_words', 1)]
# ```
#
# The spam fails the repeated-lines rule and the fragment fails the word count. But look closer: 14
# documents failed, so 12 real pages failed too. Most are lists of article previews that end in
# "...". Some of those are fine to drop; others may be casualties. Always read a few removed
# documents before you trust a rule.

# %% [markdown]
# ## 4. Exact duplicates
#
# The web repeats itself: mirrors, reposts, templates. Training on the same text twice wastes compute
# and makes the model memorize. Exact duplicates are easy: **hash** each document after small
# clean-ups (lower case, single spaces), and keep only the first of each hash. A hash is a short
# fingerprint that changes completely if the text changes at all.

# %% tags=["export=omni/data/pipeline/dedup.py"]
import hashlib
import random
import re

import numpy as np


def normalize(text):
    """Lower-case and collapse whitespace, so trivial differences do not hide a duplicate."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def exact_dedup(docs):
    """Return (kept indices, removed indices): keep the first document of each normalized hash."""
    seen, kept, removed = set(), [], []
    for i, doc in enumerate(docs):
        digest = hashlib.sha1(normalize(doc).encode("utf-8")).hexdigest()
        (removed if digest in seen else kept).append(i)
        seen.add(digest)
    return kept, removed

# %% [markdown]
# ## 5. Near duplicates with MinHash
#
# Near-copies differ by a word or a date, so their hashes differ completely. We need a similarity
# measure instead. Cut each document into **shingles**: every run of 5 consecutive words. Two
# documents are similar if they share most shingles. The **Jaccard similarity** of two sets is
# shared items divided by all distinct items.
#
# **By hand:** sets {a, b, c} and {b, c, d} share 2 items out of 4 distinct ones: Jaccard 0.5.
#
# Comparing every pair is too slow: a million documents make half a trillion pairs. **MinHash**
# fixes that. It squeezes each shingle set into a short **signature** of 128 numbers. The fraction of
# positions where two signatures agree estimates their Jaccard similarity.

# %% tags=["export=omni/data/pipeline/dedup.py"]
PRIME = 4294967291  # largest prime below 2**32, so (a * x + b) stays exact in 64-bit integers


def shingles(text, k=5):
    """The set of k-word shingles of a document, each hashed to a 32-bit number."""
    words = normalize(text).split()
    grams = {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "little")
            for g in grams}


def jaccard(a, b):
    """Shared items divided by all distinct items."""
    return len(a & b) / len(a | b) if a or b else 1.0


class MinHasher:
    """Signatures whose agreement rate estimates Jaccard similarity."""

    def __init__(self, num_perm=128, seed=0):
        rng = random.Random(seed)
        self.a = np.array([rng.randrange(1, PRIME) for _ in range(num_perm)], np.uint64)[:, None]
        self.b = np.array([rng.randrange(0, PRIME) for _ in range(num_perm)], np.uint64)[:, None]

    def signature(self, shingle_set):
        """For each of num_perm random hash functions (a * x + b) mod PRIME, the smallest value."""
        values = np.fromiter(shingle_set, dtype=np.uint64)[None, :] % np.uint64(PRIME)
        return ((self.a * values + self.b) % np.uint64(PRIME)).min(axis=1).tolist()

# %% [markdown]
# Signatures still need comparing. **Locality-sensitive hashing (LSH)** groups them cheaply. Split
# each signature into 16 bands of 8 numbers. Two documents become a candidate pair if any band is
# identical. Then we check each candidate's real Jaccard similarity.
#
# The chance that a pair with similarity s shares at least one band is 1 − (1 − s⁸)¹⁶. That is
# about 0.98 for s = 0.8, and about 0.01 for s = 0.3. Similar pairs almost always meet, and unlike
# pairs almost never do.

# %% tags=["export=omni/data/pipeline/dedup.py"]
def near_duplicates(docs, threshold=0.8, num_perm=128, bands=16, k=5):
    """Set of index pairs (i, j), i < j, whose shingle Jaccard similarity is >= threshold."""
    hasher, rows = MinHasher(num_perm), num_perm // bands
    buckets = {}
    for i, doc in enumerate(docs):
        sig = hasher.signature(shingles(doc, k))  # keep only the short signature in memory
        for band in range(bands):
            key = (band, hash(tuple(sig[band * rows:(band + 1) * rows])))
            buckets.setdefault(key, []).append(i)
    candidates = {(i, j) for group in buckets.values() for x, i in enumerate(group)
                  for j in group[x + 1:]}
    return {(i, j) for i, j in sorted(candidates)
            if jaccard(shingles(docs[i], k), shingles(docs[j], k)) >= threshold}


def near_dedup(docs, threshold=0.8):
    """Return (kept indices, removed indices): drop the later document of each near pair."""
    drop = {j for _, j in near_duplicates(docs, threshold)}
    return [i for i in range(len(docs)) if i not in drop], sorted(drop)

# %% [markdown]
# Check the hand example, then compare the speed of LSH with comparing every pair, on 400 documents.

# %%
from omni.data.pipeline.dedup import exact_dedup, jaccard, near_duplicates, shingles

print("Jaccard({a,b,c}, {b,c,d}) =", jaccard({"a", "b", "c"}, {"b", "c", "d"}))
subset = docs[:398] + [docs[0] + " Updated.", docs[1]]
start = time.perf_counter()
sets = [shingles(d) for d in subset]
brute = {(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))
         if jaccard(sets[i], sets[j]) >= 0.8}
t_brute = time.perf_counter() - start
start = time.perf_counter()
lsh = near_duplicates(subset)
t_lsh = time.perf_counter() - start
print(f"same pairs: {brute == lsh} {sorted(lsh)}")
print(f"all pairs: {t_brute:.2f} s   MinHash + LSH: {t_lsh:.2f} s")

# %% [markdown]
# **Expected output** (timings depend on your machine)
#
# ```text
# Jaccard({a,b,c}, {b,c,d}) = 0.5
# same pairs: True [(0, 398), (1, 399)]
# all pairs: 2.17 s   MinHash + LSH: 0.26 s
# ```
#
# Both find the same pairs, and LSH is already about 8 times faster at 400 documents. The gap keeps
# growing: comparing all pairs grows with the square of the count, while MinHash with LSH grows in a
# straight line. At a million documents, all pairs would
# take years; LSH takes hours, and spreads across many machines.

# %% [markdown]
# ## 6. Decontamination
#
# If test questions leak into training data, test scores lie: the model has seen the answers. So we
# remove any training document that shares a long word sequence with a test set. A shared run of
# 13 words almost never happens by chance. This cell becomes `decontam.py`.

# %% tags=["export=omni/data/pipeline/decontam.py"]
import re


def ngrams(text, n):
    """The set of n-word sequences in a text (lower case, punctuation removed)."""
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


class Decontaminator:
    """Flags documents that share any n-word sequence with the evaluation texts."""

    def __init__(self, eval_texts, n=13):
        self.n = n
        self.bad = set().union(*(ngrams(t, n) for t in eval_texts)) if eval_texts else set()

    def contaminated(self, doc):
        """True if `doc` contains any n-gram from the evaluation texts."""
        return not self.bad.isdisjoint(ngrams(doc, self.n))

# %% [markdown]
# ## 7. The whole cleaning pipeline
#
# Now chain the steps, and count what each one removed. The *report* is as important as the
# clean data: it is how you notice a rule that throws away too much. First, each step as a function
# that returns the documents it keeps and what it counted. This becomes `clean.py`.

# %% tags=["export=omni/data/pipeline/clean.py"]
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from omni.data.pipeline.decontam import Decontaminator
from omni.data.pipeline.dedup import exact_dedup, near_dedup
from omni.data.pipeline.download import iter_text_documents
from omni.data.pipeline.filters import DEFAULT_RULES, quality_reason

SEPARATOR = "\n<|eos|>\n"


def filter_step(docs, rules):
    """Keep documents that pass every rule; count the others by the rule they broke."""
    counts, kept = Counter(), []
    for doc in docs:
        reason = quality_reason(doc, rules)
        if reason:
            counts[f"filter:{reason}"] += 1
        else:
            kept.append(doc)
    return kept, dict(counts)


def exact_step(docs):
    """Drop exact copies (after lower-casing and joining spaces)."""
    idx, removed = exact_dedup(docs)
    return [docs[i] for i in idx], {"exact_duplicates": len(removed)}


def near_step(docs, threshold):
    """Drop near-copies found with MinHash and LSH."""
    idx, removed = near_dedup(docs, threshold)
    return [docs[i] for i in idx], {"near_duplicates": len(removed)}

# %% [markdown]
# Decontamination is the last step. Then a practical problem: on a billion tokens, each step takes
# hours, and a long job may stop halfway. So each step can save its result in a *work folder*. A
# rerun loads the finished steps instead of redoing them. A fingerprint of the documents and the
# settings makes sure it never reuses results that belong to something else.

# %% tags=["export=omni/data/pipeline/clean.py"]
def decontam_step(docs, eval_texts):
    """Drop documents that share a long word sequence with an evaluation text."""
    deco = Decontaminator(list(eval_texts))
    flags = [deco.contaminated(d) for d in docs]
    return [d for d, bad in zip(docs, flags, strict=True) if not bad], {"contaminated": sum(flags)}


def cached_step(work_dir, name, step, docs):
    """Run step(docs) -> (kept, counts), or load the result a previous run saved in work_dir."""
    if work_dir is None:
        return step(docs)
    text, done = work_dir / f"{name}.txt", work_dir / f"{name}.json"
    if done.exists():
        return list(iter_text_documents(text)), json.loads(done.read_text(encoding="utf-8"))
    kept, counts = step(docs)
    text.write_text(SEPARATOR.join(kept) + SEPARATOR, encoding="utf-8")
    done.write_text(json.dumps(counts), encoding="utf-8")  # written last: marks the step finished
    return kept, counts


def prepare_work_dir(work_dir, docs, settings):
    """Create work_dir; empty it first if it holds results for other documents or settings."""
    digest = hashlib.sha256()
    for doc in docs:
        digest.update(doc.encode("utf-8") + b"\0")
    stamp, marker = {**settings, "documents": digest.hexdigest()}, Path(work_dir) / "settings.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != stamp:
        shutil.rmtree(work_dir)
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(stamp), encoding="utf-8")
    return Path(work_dir)

# %% [markdown]
# Finally, the pipeline: four steps in order, each one cached when a work folder is given.

# %% tags=["export=omni/data/pipeline/clean.py"]
def clean_documents(docs, eval_texts=(), rules=DEFAULT_RULES, near_threshold=0.8, work_dir=None):
    """Filter, deduplicate and decontaminate. Returns (kept documents, report dict)."""
    eval_texts = list(eval_texts)
    settings = {"rules": rules, "near_threshold": near_threshold,
                "eval": hashlib.sha256("\0".join(eval_texts).encode("utf-8")).hexdigest()}
    work_dir = prepare_work_dir(work_dir, docs, settings) if work_dir else None
    steps = [("filters", lambda d: filter_step(d, rules)), ("exact", exact_step),
             ("near", lambda d: near_step(d, near_threshold)),
             ("decontam", lambda d: decontam_step(d, eval_texts))]
    report, kept = {"documents_in": len(docs)}, docs
    for name, step in steps:
        kept, counts = cached_step(work_dir, name, step, kept)
        report.update(counts)
    report["documents_out"] = len(kept)
    return kept, report

# %% [markdown]
# Run it on our sample plus the planted junk. The test question stands in for an evaluation set.

# %%
from omni.data.pipeline.clean import clean_documents

start = time.perf_counter()
clean, report = clean_documents(raw, eval_texts=[question])
for key, value in report.items():
    print(f"{key:30s} {value}")
print(f"({time.perf_counter() - start:.1f} s)")

# %% [markdown]
# **Expected output**
#
# ```text
# documents_in                   1029
# filter:max_symbol_ratio        3
# filter:max_ellipsis_lines      8
# filter:min_alpha_fraction      1
# filter:max_dup_line_fraction   1
# filter:min_words               1
# exact_duplicates               2
# near_duplicates                1
# contaminated                   1
# documents_out                  1011
# (1.6 s)
# ```
#
# Every planted problem was caught: two exact copies, one near-copy, one leaked question, and the
# spam and fragment in the filters.

# %% [markdown]
# ## 8. Mixing sources
#
# A training set usually mixes sources: web text, code, math, books. The **mixture weights** decide
# how much of each the model sees. A sampler draws the source of each next document so that, over
# time, the shares match the weights. This becomes `mix.py`.

# %% tags=["export=omni/data/pipeline/mix.py"]
import random


class MixtureSampler:
    """Draws source names so that their long-run shares match the given weights."""

    def __init__(self, weights, seed=0):
        total = sum(weights.values())
        self.names = list(weights)
        self.weights = [w / total for w in weights.values()]
        self.rng = random.Random(seed)

    def sample(self):
        """One source name."""
        return self.rng.choices(self.names, self.weights)[0]

    def sample_many(self, n):
        """n source names."""
        return self.rng.choices(self.names, self.weights, k=n)


def mix(sources, weights, n_docs, seed=0):
    """Yield n_docs documents, choosing each from `sources` (name -> iterator) by `weights`."""
    sampler = MixtureSampler(weights, seed)
    for _ in range(n_docs):
        yield next(sources[sampler.sample()])

# %% [markdown]
# Check the shares over 10,000 draws.

# %%
from omni.data.pipeline.mix import MixtureSampler

draws = Counter(MixtureSampler({"web": 0.7, "code": 0.2, "math": 0.1}).sample_many(10_000))
print({name: count / 10_000 for name, count in draws.items()})

# %% [markdown]
# **Expected output**
#
# ```text
# {'code': 0.2045, 'web': 0.6998, 'math': 0.0957}
# ```

# %% [markdown]
# ## 9. Packing with document masks
#
# Documents have different lengths, but training wants fixed-length rows. Padding short documents
# wastes compute. **Packing** concatenates documents and cuts the stream into full rows instead.
#
# One catch: a row now holds pieces of several documents. Without care, a token could attend to an
# unrelated document before it. A **document mask** blocks that. Chapter 06's model accepts
# `doc_ids` and does exactly this.
#
# **By hand:** documents [1, 2, 3], [4, 5] and [6, 7, 8, 9] in rows of 4 give [1, 2, 3, 4] and
# [5, 6, 7, 8]. The second row starts in the middle of the second document. This becomes `pack.py`.

# %% tags=["export=omni/data/pipeline/pack.py"]
import numpy as np
import torch


def pack_documents(token_lists, seq_len):
    """Concatenate documents into rows of seq_len tokens; drop the last partial row.

    Returns (tokens, doc_ids), both (rows, seq_len). doc_ids restart at 0 in every row.
    """
    tokens, owner = [], []
    for d, ids in enumerate(token_lists):
        tokens.extend(ids)
        owner.extend([d] * len(ids))
    n_rows = len(tokens) // seq_len
    tokens = np.array(tokens[: n_rows * seq_len]).reshape(n_rows, seq_len)
    owner = np.array(owner[: n_rows * seq_len]).reshape(n_rows, seq_len)
    return tokens, owner - owner[:, :1]


def document_mask(doc_ids):
    """Bool (T, T) for one row: causal, and only within the same document."""
    same = doc_ids[:, None] == doc_ids[None, :]
    return same & torch.ones_like(same).tril().bool()

# %% [markdown]
# Check the hand example, then confirm that a packed document gets the same loss as the same document
# on its own.

# %%
import torch.nn.functional as F

from omni.data.pipeline.pack import pack_documents
from omni.nn.modern.model import ModernConfig, ModernGPT

rows, ids = pack_documents([[1, 2, 3], [4, 5], [6, 7, 8, 9]], seq_len=4)
print(rows.tolist(), ids.tolist())
model = ModernGPT(ModernConfig(vocab_size=40, seq_len=64, d_model=32, n_layers=2, n_heads=4)).eval()
a, b = torch.randint(0, 40, (1, 9)), torch.randint(0, 40, (1, 11))
with torch.no_grad():
    both, _ = model(torch.cat([a, b], 1), doc_ids=torch.tensor([[0] * 9 + [1] * 11]))
    alone, _ = model(b)
same = torch.allclose(F.cross_entropy(both[0, 9:-1], b[0, 1:]),
                      F.cross_entropy(alone[0, :-1], b[0, 1:]), atol=1e-5)
print("packed equals unpacked:", same)

# %% [markdown]
# **Expected output**
#
# ```text
# [[1, 2, 3, 4], [5, 6, 7, 8]] [[0, 0, 0, 1], [0, 1, 1, 1]]
# packed equals unpacked: True
# ```

# %% [markdown]
# ## 10. Sharding
#
# Finally, tokenize the clean documents and write them to disk in the format Chapter 05's loader
# reads. For billions of tokens, we write many files of fixed size, called **shards**, so several
# machines can read different shards at once. This becomes `shards.py`.

# %% tags=["export=omni/data/pipeline/shards.py"]
import json
from pathlib import Path

import numpy as np


def write_shards(token_lists, out_dir, tokens_per_shard=100_000_000, prefix="train"):
    """Stream token lists into out_dir/{prefix}_000.bin, ... (uint16) plus an index file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buffer, files = [], []
    def flush():
        """Write the buffer as the next shard."""
        files.append(f"{prefix}_{len(files):03d}.bin")
        np.array(buffer, dtype=np.uint16).tofile(out_dir / files[-1])
        buffer.clear()
    for ids in token_lists:
        buffer.extend(ids)
        while len(buffer) >= tokens_per_shard:
            rest = buffer[tokens_per_shard:]
            del buffer[tokens_per_shard:]
            flush()
            buffer.extend(rest)
    if buffer:
        flush()
    (out_dir / f"{prefix}_index.json").write_text(json.dumps({"shards": files}), encoding="utf-8")
    return files

# %% [markdown]
# Write the clean sample as shards of 500,000 tokens with the Chapter 02 tokenizer.

# %%
from omni.data.pipeline.shards import write_shards
from omni.tokenizers.bpe import BPETokenizer

tok = BPETokenizer.train("\n".join(clean)[:1_000_000], vocab_size=2048)
eos = tok.special["<|eos|>"]
files = write_shards((tok.encode(d) + [eos] for d in clean), "../../runs/ch07-notebook/shards",
                     tokens_per_shard=500_000)
print(files)

# %% [markdown]
# **Expected output**
#
# ```text
# ['train_000.bin', 'train_001.bin', 'train_002.bin', 'train_003.bin']
# ```

# %% [markdown]
# ## 11. A look ahead: multimodal pairs
#
# Later parts pair text with other data. The ideas in this chapter carry over: filter, deduplicate,
# decontaminate and mix. Only the record changes. Typical records look like these:
#
# ```text
# {"image": "images/000123.jpg", "text": "A red bicycle leaning on a brick wall."}
# {"audio": "audio/000045.flac", "text": "the quick brown fox", "seconds": 2.4}
# {"video": "clips/0007.mp4", "audio": "clips/0007.flac", "question": "...", "answer": "..."}
# ```
#
# Image deduplication uses image fingerprints instead of shingles. Audio filters check volume and
# speech rate instead of word lengths. Chapters 13 to 15 build those.

# %% [markdown]
# ## 12. The whole chapter in one command
#
# The function below cleans a text file from a config and writes `clean.txt` plus `report.json`.
# It goes into `summary.py`. The command `omni data clean --config ...` does the same.

# %% tags=["summary"]
def main(argv=None):
    """Clean the documents in data.path; write clean.txt and report.json to the run folder."""
    import argparse
    import json

    from omni.core.config import load_config
    from omni.core.logging import make_run_dir
    from omni.data.pipeline.clean import clean_documents
    from omni.data.pipeline.download import iter_text_documents

    parser = argparse.ArgumentParser(description="Chapter 07: data at scale")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    docs = list(iter_text_documents(cfg.resolve(cfg.data.path)))
    clean, report = clean_documents(docs)
    out = make_run_dir(cfg)
    (out / "clean.txt").write_text("\n<|eos|>\n".join(clean) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    removed = report["documents_in"] - report["documents_out"]
    print(f"kept {report['documents_out']} of {report['documents_in']} documents "
          f"(removed {removed}): {report}")

# %% [markdown]
# Run it here with the smoke config, on the plain sample.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs"])

# %% [markdown]
# **Expected output**
#
# ```text
# kept 1011 of 1023 documents (removed 12): {'documents_in': 1023, 'filter:max_symbol_ratio': 3, 'filter:max_ellipsis_lines': 8, 'filter:min_alpha_fraction': 1, 'exact_duplicates': 0, 'near_duplicates': 0, 'contaminated': 0, 'documents_out': 1011}
# ```
#
# FineWeb-Edu is already filtered, so little is removed. On raw web text, filters and
# deduplication often remove more than half of all documents.

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | A filter removes far more than expected | A threshold tuned for another language or source | Read 20 removed documents; adjust the rule |
# | Test scores look too good | Test questions leaked into training data | Decontaminate against every evaluation set you report |
# | Deduplication runs out of memory | Comparing all pairs | Use MinHash with LSH bands |
# | The model learns from one source too much | Raw source sizes used as mixture weights | Set explicit weights and check the drawn shares |
# | Tokens from one document predict another | Packed rows without a document mask | Pass `doc_ids` so attention stays inside each document |

# %% [markdown]
# ## Scale-up path
#
# - **At 10× the data:** stream everything, and write shards as you go. Never hold the corpus in
#   memory.
# - **At 100× the data:** run the steps on many machines. MinHash signatures are computed
#   independently, and LSH buckets can be split by band. Tools such as datatrove do this.
# - **For quality beyond rules:** train a small classifier that scores educational value, the way
#   FineWeb-Edu was built (bonus 01).

# %% [markdown]
# ## Recap
#
# - Read the dataset card first: source, license and processing.
# - Rule-based filters catch most junk, and their reasons tell you when a rule is too strict.
# - Hashing removes exact copies, and MinHash with LSH finds near-copies in linear time.
# - Decontamination keeps test sets honest by removing shared 13-word sequences.
# - Mixing weights decide what the model sees, and packing with document masks wastes no compute.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** add a filter rule of your own.
# 2. **Core:** measure how the near-duplicate threshold changes what is removed.
# 3. **Stretch:** compute mixture shares for an epoch-limited data budget.
#
# ## Further reading
#
# - [Tokenizers and pretraining data](../../docs/resources.md#5-tokenizers-and-pretraining-data):
#   the FineWeb paper and datatrove, which inspired this chapter.
# - [Fully open recipes](../../docs/resources.md#3-fully-open-model-recipes-weights-data-code-logs):
#   Dolma and OLMo, which publish their full data pipelines.
# - [Multimodal datasets](../../docs/resources.md#10-multimodal-datasets): where Part III's data
#   comes from.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
