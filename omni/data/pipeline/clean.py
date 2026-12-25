# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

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
