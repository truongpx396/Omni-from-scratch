# GENERATED from chapters/ch06_modern_arch/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch06_modern_arch (see its README for the explanation)."""

import torch

from omni.nn.sampling import sample_next


class KVCache:
    """Per-block keys and values (or latents) of every token seen so far."""

    def __init__(self, n_layers):
        self.layers = [None] * n_layers

    @property
    def length(self):
        """Number of tokens already in the cache."""
        first = self.layers[0]
        if first is None:
            return 0
        return first[0].shape[2] if isinstance(first, tuple) else first.shape[1]


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    """Like Chapter 04's generate, but reading each token only once thanks to the cache."""
    cache = model.new_cache()
    logits, _ = model(idx, cache=cache)
    for _ in range(max_new_tokens):
        nxt = sample_next(logits[:, -1, :], temperature, top_k, top_p)
        idx = torch.cat([idx, nxt], dim=1)
        logits, _ = model(nxt, cache=cache)
    return idx
