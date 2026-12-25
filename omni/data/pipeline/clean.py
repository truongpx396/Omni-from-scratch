# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

from collections import Counter

from omni.data.pipeline.decontam import Decontaminator
from omni.data.pipeline.dedup import exact_dedup, near_dedup
from omni.data.pipeline.filters import DEFAULT_RULES, quality_reason


def clean_documents(docs, eval_texts=(), rules=DEFAULT_RULES, near_threshold=0.8):
    """Filter, deduplicate and decontaminate. Returns (kept documents, report dict)."""
    report = Counter(documents_in=len(docs))
    kept = []
    for doc in docs:
        reason = quality_reason(doc, rules)
        if reason:
            report[f"filter:{reason}"] += 1
        else:
            kept.append(doc)
    idx, removed = exact_dedup(kept)
    report["exact_duplicates"] = len(removed)
    kept = [kept[i] for i in idx]
    idx, removed = near_dedup(kept, near_threshold)
    report["near_duplicates"] = len(removed)
    kept = [kept[i] for i in idx]
    deco = Decontaminator(list(eval_texts))
    report["contaminated"] = sum(map(deco.contaminated, kept))
    kept = [d for d in kept if not deco.contaminated(d)]
    report["documents_out"] = len(kept)
    return kept, dict(report)
