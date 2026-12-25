# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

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
