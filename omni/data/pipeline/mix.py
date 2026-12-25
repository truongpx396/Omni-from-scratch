# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

import random


class MixtureSampler:
    """Draws source names so that their long-run shares match the given weights."""

    def __init__(self, weights, seed=0):
        total = sum(weights.values())
        self.names = list(weights)
        self.weights = [w / total for w in weights.values()]
        self.rng = random.Random(seed)

    def sample(self):
        """One source name."""
        return self.rng.choices(self.names, self.weights)[0]

    def sample_many(self, n):
        """n source names."""
        return self.rng.choices(self.names, self.weights, k=n)


def mix(sources, weights, n_docs, seed=0):
    """Yield n_docs documents, choosing each from `sources` (name -> iterator) by `weights`."""
    sampler = MixtureSampler(weights, seed)
    for _ in range(n_docs):
        yield next(sources[sampler.sample()])
