# GENERATED from chapters/ch10_distributed/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch10_distributed (see its README for the explanation)."""

import torch
import torch.distributed as dist
import torch.nn as nn


class CopyToRanks(torch.autograd.Function):
    """Forward: identity. Backward: sum the gradient across ranks."""

    @staticmethod
    def forward(ctx, x):
        """Every rank already has x."""
        return x

    @staticmethod
    def backward(ctx, grad):
        """Each rank's columns contributed to x's gradient: add them up."""
        grad = grad.clone()
        dist.all_reduce(grad)
        return grad


class SumAcrossRanks(torch.autograd.Function):
    """Forward: sum the partial results across ranks. Backward: identity."""

    @staticmethod
    def forward(ctx, x):
        """Add up every rank's partial result."""
        x = x.clone()
        dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        """Every rank needs the whole gradient of the sum."""
        return grad


class ColumnParallelLinear(nn.Module):
    """This rank's share of a linear layer's outputs."""

    def __init__(self, dense, rank, world):
        super().__init__()
        rows = dense.out_features // world
        self.weight = nn.Parameter(dense.weight.detach()[rank * rows:(rank + 1) * rows].clone())

    def forward(self, x):
        """Full input -> this rank's output columns."""
        return CopyToRanks.apply(x) @ self.weight.T


class RowParallelLinear(nn.Module):
    """This rank's share of a linear layer's inputs; the partial results are summed."""

    def __init__(self, dense, rank, world):
        super().__init__()
        cols = dense.in_features // world
        self.weight = nn.Parameter(dense.weight.detach()[:, rank * cols:(rank + 1) * cols].clone())

    def forward(self, x_part):
        """This rank's input columns -> the full output, summed across ranks."""
        return SumAcrossRanks.apply(x_part @ self.weight.T)


def tp_matches_dense(rank, world):
    """True if a tensor-parallel feed-forward block matches the dense one, outputs and gradients."""
    torch.manual_seed(0)
    up, down = nn.Linear(8, 16, bias=False), nn.Linear(16, 8, bias=False)
    x = torch.randn(4, 8, requires_grad=True)
    dense = down(nn.functional.gelu(up(x)))
    dense.square().sum().backward()
    col, row = ColumnParallelLinear(up, rank, world), RowParallelLinear(down, rank, world)
    xt = x.detach().clone().requires_grad_(True)
    out = row(nn.functional.gelu(col(xt)))
    out.square().sum().backward()
    rows = 16 // world
    mine = slice(rank * rows, (rank + 1) * rows)
    return (torch.allclose(out, dense, atol=1e-5) and torch.allclose(xt.grad, x.grad, atol=1e-5)
            and torch.allclose(col.weight.grad, up.weight.grad[mine], atol=1e-5)
            and torch.allclose(row.weight.grad, down.weight.grad[:, mine], atol=1e-5))
