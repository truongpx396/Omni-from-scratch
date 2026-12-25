# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

import math
import re
from collections import Counter

MODEL_KINDS, GROUP = {"image"}, "vision"


def normalize_answer(text):
    """Lower case, no punctuation, no articles, single spaces."""
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return " ".join(w for w in words if w not in {"a", "an", "the"})


def ngram_counts(text, n):
    """Counter of the n-word sequences in a normalized text."""
    words = normalize_answer(text).split()
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def tfidf(counts, df, n_docs):
    """Weight each n-gram count by how rare the n-gram is across the references."""
    return {g: c * math.log(n_docs / df.get(g, 1) + 1) for g, c in counts.items()}


def cosine(v, w):
    """Cosine similarity of two sparse vectors (dicts)."""
    norm = math.sqrt(sum(x * x for x in v.values()) * sum(x * x for x in w.values()))
    return sum(x * w.get(g, 0.0) for g, x in v.items()) / norm if norm else 0.0


def cider_lite(candidates, references):
    """Mean over captions and n = 1..4 of the TF-IDF cosine with its references, times 10."""
    total = 0.0
    for n in range(1, 5):
        docs = [set().union(*(ngram_counts(r, n) for r in refs)) for refs in references]
        df = Counter(g for doc in docs for g in doc)
        for cand, refs in zip(candidates, references, strict=True):
            v = tfidf(ngram_counts(cand, n), df, len(docs))
            total += sum(cosine(v, tfidf(ngram_counts(r, n), df, len(docs))) for r in refs) / len(
                refs)
    return 10 * total / (4 * len(candidates))


def run(bundle, n=None):
    """{"vqa_mini": accuracy, "caption_cider_mini": CIDEr-lite} on held-out shape scenes."""
    from omni.data.multimodal.collate import to_images
    from omni.data.multimodal.image_text import make_scene
    from omni.vision.vlm import answer

    device = next(bundle.model.parameters()).device
    right, total, captions, refs = 0, 0, [], []
    for i in range(n or 50):
        scene = make_scene(10**7 + i)
        image = {"image": to_images([scene["image"]], bundle.cfg.vision.image_size).to(device)}
        for qa in scene["qa"]:
            said = answer(bundle.model, bundle.tok, image, f"<|image|>{qa['q']}")
            right, total = right + (normalize_answer(said) == normalize_answer(qa["a"])), total + 1
        captions.append(answer(bundle.model, bundle.tok, image, "<|image|>caption:", 24))
        refs.append([scene["caption"]])
    return {"vqa_mini": right / total, "caption_cider_mini": cider_lite(captions, refs)}
