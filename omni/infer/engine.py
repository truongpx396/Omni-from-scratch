# GENERATED from chapters/ch23_inference_serving/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch23_inference_serving (see its README for the explanation)."""

import torch


def forward_masked(model, ids, cache, real):
    """Chapter 06's forward pass with a padding mask; real (B, keys so far) marks real tokens."""
    if model.pos_emb is not None:
        raise ValueError("batched decoding needs rotary positions (model.pos = 'rope')")
    pos, new = cache.length, ids.shape[1]
    keys = torch.arange(pos + new, device=ids.device)
    self_only = keys[None, :] == (pos + torch.arange(new, device=ids.device))[:, None]
    mask = (real[:, None, None, :] | self_only[None, None]).contiguous()  # (B, 1, new, keys)
    x = model.tok_emb(ids)
    for i, block in enumerate(model.blocks):
        x, cache.layers[i], _ = block(x, pos, cache.layers[i], mask)
    return model.head(model.norm(x))


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens, stop_id=None):
    """Greedy answers to several prompts at once: a list of new-token lists."""
    device = next(model.parameters()).device
    width = max(len(p) for p in prompts)
    ids = torch.zeros(len(prompts), width, dtype=torch.long, device=device)
    real = torch.zeros(len(prompts), width, dtype=torch.bool, device=device)
    for row, p in enumerate(prompts):
        ids[row, width - len(p):], real[row, width - len(p):] = torch.tensor(p), True
    cache, out = model.new_cache(), [[] for _ in prompts]
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    logits = forward_masked(model, ids, cache, real)
    for _ in range(max_new_tokens):
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        for row in range(len(prompts)):
            if not done[row]:
                out[row].append(int(token[row]))
        done |= (token[:, 0] == stop_id) if stop_id is not None else done
        if done.all():
            break
        real = torch.cat([real, torch.ones_like(token, dtype=torch.bool)], dim=1)
        logits = forward_masked(model, token, cache, real)
    return [row[:row.index(stop_id) + 1] if stop_id in row else row for row in out]
