# GENERATED from chapters/ch04_gpt/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch04_gpt (see its README for the explanation)."""

import torch


def sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    """Pick one token id per row of logits (batch, vocab). temperature=0 means greedy."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        drop = probs.cumsum(dim=-1) - probs >= top_p  # everything after reaching p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    if generator is not None and generator.device != probs.device:
        # A seeded CPU generator with a model on a GPU: sample where the generator lives.
        picked = torch.multinomial(probs.to(generator.device), 1, generator=generator)
        return picked.to(probs.device)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def stream(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, eos_id=None,
           generator=None):
    """Yield new token ids one at a time (batch size 1), stopping early at eos_id."""
    idx = idx.to(next(model.parameters()).device)  # the prompt goes where the model is
    for _ in range(max_new_tokens):
        context = idx[:, -model.config.seq_len:]
        logits, _ = model(context)
        nxt = sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, nxt], dim=1)
        yield nxt.item() if nxt.numel() == 1 else nxt
        if eos_id is not None and nxt.numel() == 1 and nxt.item() == eos_id:
            return


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, generator=None):
    """Return idx extended by max_new_tokens sampled tokens (any batch size)."""
    idx = idx.to(next(model.parameters()).device)  # the prompt goes where the model is
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.config.seq_len:])
        nxt = sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, nxt], dim=1)
    return idx
