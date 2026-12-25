# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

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
