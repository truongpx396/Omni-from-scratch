# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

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
