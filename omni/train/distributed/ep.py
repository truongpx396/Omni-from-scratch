# GENERATED from chapters/ch10_distributed/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch10_distributed (see its README for the explanation)."""

import torch
import torch.distributed as dist

from omni.nn.modern.moe import MoE


def exchange(tensor, send_counts, recv_counts):
    """All-to-all with uneven splits along the first dimension."""
    out = tensor.new_empty((sum(recv_counts), *tensor.shape[1:]))
    dist.all_to_all_single(out, tensor.contiguous(), recv_counts, send_counts)
    return out


@torch.no_grad()
def expert_parallel(moe, x, rank, world):
    """Chapter 06's MoE forward pass with experts split across ranks (each runs only its own)."""
    flat = x.reshape(-1, x.shape[-1])
    weights, experts, _ = moe.route(flat)
    per_rank = moe.n_experts // world
    token = torch.arange(len(flat)).repeat_interleave(moe.top_k)
    expert, weight = experts.flatten(), weights.flatten()
    order = torch.argsort(expert // per_rank, stable=True)  # group the pairs by owning rank
    token, expert, weight = token[order], expert[order], weight[order]
    send = torch.bincount(expert // per_rank, minlength=world)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    send, recv = send.tolist(), recv.tolist()
    arrived, ids = exchange(flat[token], send, recv), exchange(expert, send, recv)
    done = torch.zeros_like(arrived)
    for e in range(rank * per_rank, (rank + 1) * per_rank):  # this rank's experts only
        mine = ids == e
        if mine.any():
            done[mine] = moe.experts[e](arrived[mine])
    back = exchange(done, recv, send)
    out = torch.zeros_like(flat)
    out.index_add_(0, token, back * weight[:, None])
    return out.view_as(x)


def ep_matches_local(rank, world):
    """True if the expert-parallel forward pass equals the whole MoE layer on this rank's tokens."""
    torch.manual_seed(0)
    moe = MoE(d_model=8, hidden=16, n_experts=2 * world, top_k=2)
    torch.manual_seed(10 + rank)  # every rank has different tokens
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        whole = moe(x)[0]
    return torch.allclose(expert_parallel(moe, x, rank, world), whole, atol=1e-5)
