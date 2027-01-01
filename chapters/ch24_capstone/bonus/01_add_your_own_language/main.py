"""Add a language to a trained tokenizer without breaking existing token ids (bonus 01).

    uv run python chapters/ch24_capstone/bonus/01_add_your_own_language/main.py
"""

import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

import torch

from omni.tokenizers.bpe import SPLIT_PATTERN, BPETokenizer, merge

ROOT = Path(__file__).resolve().parents[4]


def more_merges(tok, text, n):
    """n new merges learned on text as the existing tokenizer splits it (ids stay meaningful)."""
    words = Counter(tuple(tok._encode_chunk(c)) for c in re.findall(SPLIT_PATTERN, text))
    seqs, freqs = [list(w) for w in words], list(words.values())
    merges, next_id = [], 256 + len(tok.merges)
    for _ in range(n):
        counts = Counter()
        for seq, f in zip(seqs, freqs, strict=True):
            for pair in pairwise(seq):
                counts[pair] += f
        if not counts:
            break
        best = counts.most_common(1)[0][0]
        seqs = [merge(seq, best, next_id) for seq in seqs]
        merges.append(best)
        next_id += 1
    return merges


def extend(tok, text, n):
    """(new tokenizer, {old special id: new special id})."""
    new = BPETokenizer(tok.merges + more_merges(tok, text, n), list(tok.special), tok.pattern)
    return new, {tok.special[name]: new.special[name] for name in tok.special}


def resize_embeddings(weight, old, new, special_map):
    """A new embedding table: old rows kept, specials moved, new merges = mean of their parts."""
    table = torch.zeros(new.vocab_size, weight.shape[1])
    n_old = len(old.vocab)
    table[:n_old] = weight[:n_old]
    for old_id, new_id in special_map.items():
        table[new_id] = weight[old_id]
    for i, (a, b) in enumerate(new.merges[len(old.merges):]):
        table[n_old + i] = (table[a] + table[b]) / 2
    return table


def main():
    """Extend an English tokenizer with Spanish merges and check every promise."""
    english = (ROOT / "data/samples/text/fineweb_edu_sample.txt").read_text(encoding="utf-8")
    spanish = (ROOT / "data/samples/text/spanish_sample.txt").read_text(encoding="utf-8")
    old = BPETokenizer.train(english[:300_000], 600)
    new, specials = extend(old, spanish, 120)
    sample = "El perro corre en el parque. La niña lee un libro."
    print(f"Spanish tokens per sentence: {len(old.encode(sample))} -> {len(new.encode(sample))}")
    kept = all(new.vocab[i] == old.vocab[i] for i in range(len(old.vocab)))
    print(f"every existing token keeps its bytes: {kept}")
    weight = torch.randn(old.vocab_size, 16)
    table = resize_embeddings(weight, old, new, specials)
    moved = all(torch.equal(table[new.special[k]], weight[old.special[k]]) for k in old.special)
    print(f"special tokens moved with their embeddings: {moved}")
    print(f"round trip: {new.decode(new.encode(sample)) == sample}")


if __name__ == "__main__":
    main()
