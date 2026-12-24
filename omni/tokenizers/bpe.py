# GENERATED from chapters/ch02_tokenization/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch02_tokenization (see its README for the explanation)."""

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


SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""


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


SPECIAL_TOKENS = [
    "<|bos|>", "<|eos|>", "<|pad|>", "<|im_start|>", "<|im_end|>",
    "<|image|>", "<|audio|>", "<|video|>",
]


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
