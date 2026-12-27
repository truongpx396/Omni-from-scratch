# GENERATED from chapters/ch10_distributed/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch10_distributed (see its README for the explanation)."""

import torch
import torch.distributed as dist
import torch.nn as nn


def broadcast_parameters(model, src=0):
    """Make every rank's weights equal to rank src's."""
    for p in model.parameters():
        dist.broadcast(p.data, src)


def data_parallel(model):
    """Broadcast the weights, then average each gradient across ranks as soon as it is ready."""
    broadcast_parameters(model)
    world = dist.get_world_size()

    def average(p):
        """All-reduce one parameter's gradient and divide by the world size."""
        dist.all_reduce(p.grad)
        p.grad.div_(world)

    for p in model.parameters():
        if p.requires_grad:
            p.register_post_accumulate_grad_hook(average)
    return model


def tiny_model(seed=0):
    """A small two-layer network, the same on every rank for a given seed."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 1))


def ddp_matches_single(rank, world):
    """True if data-parallel gradients equal single-process gradients on the full batch."""
    torch.manual_seed(1)
    x, y = torch.randn(8 * world, 6), torch.randn(8 * world, 1)
    single = tiny_model(seed=0)
    nn.functional.mse_loss(single(x), y).backward()
    model = data_parallel(tiny_model(seed=rank))  # different seeds: the broadcast fixes them
    mine = slice(8 * rank, 8 * (rank + 1))
    nn.functional.mse_loss(model(x[mine]), y[mine]).backward()
    return all(torch.allclose(a.grad, b.grad, atol=1e-6)
               for a, b in zip(model.parameters(), single.parameters(), strict=True))
