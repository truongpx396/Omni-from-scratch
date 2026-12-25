"""Reference tests for the data pipeline: dedup, filters, decontamination and mixing."""

import random

import pytest

from omni.data.pipeline.decontam import Decontaminator
from omni.data.pipeline.dedup import exact_dedup, jaccard, near_duplicates, shingles
from omni.data.pipeline.filters import quality_reason
from omni.data.pipeline.mix import MixtureSampler

WORDS = ("river mountain science history music garden energy planet ocean forest market city "
         "language number theory method student teacher library engine signal water").split()


def make_doc(seed, n=200):
    """A pseudo-random document of n words from a small vocabulary."""
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(n))


def test_exact_dedup_ignores_case_and_spacing():
    docs = ["Hello  world. This is it.", "hello world. this is it.", "Something else entirely."]
    kept, removed = exact_dedup(docs)
    assert kept == [0, 2] and removed == [1]


def test_near_duplicates_match_true_jaccard():
    base = make_doc(1)
    near = base.rsplit(" ", 1)[0] + " lighthouse"           # one word changed at the end
    edited = " ".join(w if i % 4 else "zebra" for i, w in enumerate(base.split()))  # 25% changed
    other = make_doc(2)
    docs = [base, near, edited, other]
    true = {(i, j) for i in range(4) for j in range(i + 1, 4)
            if jaccard(shingles(docs[i]), shingles(docs[j])) >= 0.8}
    assert true == {(0, 1)}
    assert near_duplicates(docs, threshold=0.8) == true


@pytest.mark.parametrize("doc, reason", [
    (" ".join(["This is a normal sentence about rivers and mountains."] * 8), None),
    ("Too short to keep.", "min_words"),
    (" ".join(["$$$ ### @@@ %%% !!!"] * 40) + " " + " ".join(["word"] * 60), "max_symbol_ratio"),
    ("\n".join(["Buy now and save big today on everything you need"] * 12), "max_dup_line_fraction"),
])
def test_quality_filters_on_labeled_examples(doc, reason):
    assert quality_reason(doc) == reason


def test_decontamination_flags_eval_overlap():
    question = ("which planet in our solar system has the largest number of known moons orbiting "
                "around it today")
    deco = Decontaminator([question], n=8)
    assert deco.contaminated("A study guide. " + question + " The answer is Saturn.")
    assert not deco.contaminated(make_doc(3))


def test_mixture_sampler_hits_target_proportions():
    weights = {"web": 0.6, "code": 0.25, "math": 0.15}
    draws = MixtureSampler(weights, seed=0).sample_many(100_000)
    for name, w in weights.items():
        assert abs(draws.count(name) / 100_000 - w) < 0.01
