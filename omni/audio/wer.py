# GENERATED from chapters/ch14_audio/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch14_audio (see its README for the explanation)."""

def edit_counts(ref, hyp):
    """(substitutions, deletions, insertions) of the cheapest way to turn word list ref into hyp."""
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]  # (cost, subs, dels, ins) per prefix
    for i in range(1, len(ref) + 1):
        row = [(i, 0, i, 0)]
        for j in range(1, len(hyp) + 1):
            diag, up, left = prev[j - 1], prev[j], row[j - 1]
            change = ref[i - 1] != hyp[j - 1]
            row.append(min((diag[0] + change, diag[1] + change, diag[2], diag[3]),
                           (up[0] + 1, up[1], up[2] + 1, up[3]),
                           (left[0] + 1, left[1], left[2], left[3] + 1)))
        prev = row
    return prev[-1][1:]


def wer(refs, hyps):
    """Word error rate over a corpus: all edits divided by all reference words."""
    edits = words = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        edits += sum(edit_counts(ref.split(), hyp.split()))
        words += len(ref.split())
    return edits / max(words, 1)
