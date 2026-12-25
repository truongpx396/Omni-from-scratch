# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

from omni.data.pipeline.decontam import ngrams


def contaminated_items(test_texts, corpus_lines, n=8):
    """Indices of test texts that share an n-word sequence with any line of the corpus."""
    seen = set()
    for line in corpus_lines:
        seen |= ngrams(line, n)
    return [i for i, text in enumerate(test_texts) if not seen.isdisjoint(ngrams(text, n))]


def contamination_report(test_texts, corpus_path, n=8, max_lines=None):
    """{"items", "contaminated", "share", "indices"} for a test set against a text corpus."""
    with open(corpus_path, encoding="utf-8", errors="replace") as f:
        lines = [line for i, line in enumerate(f) if max_lines is None or i < max_lines]
    bad = contaminated_items(test_texts, lines, n)
    return {"items": len(test_texts), "contaminated": len(bad),
            "share": len(bad) / max(1, len(test_texts)), "indices": bad}
