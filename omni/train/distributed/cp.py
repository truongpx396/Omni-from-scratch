# GENERATED from chapters/ch10_distributed/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch10_distributed (see its README for the explanation)."""

import torch
import torch.distributed as dist


def merge(out, lse, scores, values):
    """Fold one block of attention scores into a running (output, log-sum-exp) pair."""
    block_lse = torch.logsumexp(scores, dim=-1)
    new_lse = torch.logaddexp(lse, block_lse)
    block = torch.softmax(scores, dim=-1) @ values
    keep, add = torch.exp(lse - new_lse)[..., None], torch.exp(block_lse - new_lse)[..., None]
    return out * keep + block * add, new_lse


def ring_attention(q, k, v, rank, world):
    """Causal attention of this rank's chunk (B, H, T, D) over the whole sequence, via a ring."""
    out, lse = torch.zeros_like(q), torch.full(q.shape[:-1], -float("inf"))
    kv, scale = torch.stack([k, v]), q.shape[-1] ** -0.5
    for step in range(world):
        source = (rank - step) % world  # the rank whose chunk we hold now
        if source <= rank:  # later chunks are in the future: causal attention skips them
            scores = (q @ kv[0].transpose(-1, -2)) * scale
            if source == rank:
                own = torch.ones(q.shape[2], q.shape[2], dtype=torch.bool).tril()
                scores = scores.masked_fill(~own, -float("inf"))
            out, lse = merge(out, lse, scores, kv[1])
        if step < world - 1:  # pass the chunk on to the next rank
            incoming = torch.empty_like(kv)
            requests = [dist.isend(kv.contiguous(), (rank + 1) % world),
                        dist.irecv(incoming, (rank - 1) % world)]
            for request in requests:
                request.wait()
            kv = incoming
    return out


def cp_matches_full(rank, world):
    """True if ring attention on this rank's chunk equals full causal attention there."""
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 2, 4 * world, 8) for _ in range(3))
    full = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    mine = slice(4 * rank, 4 * (rank + 1))
    return torch.allclose(ring_attention(q[:, :, mine], k[:, :, mine], v[:, :, mine], rank, world),
                          full[:, :, mine], atol=1e-5)
