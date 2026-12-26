# GENERATED from chapters/ch10_distributed/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch10_distributed (see its README for the explanation)."""

import torch
import torch.distributed as dist
import torch.nn as nn


def one_f_one_b(stage, stages, micro):
    """The 1F1B order for one stage: [("F", 0), ("F", 1), ("B", 0), ...]."""
    warm = min(stages - stage - 1, micro)
    order, forward, backward = [("F", i) for i in range(warm)], warm, 0
    while backward < micro:
        if forward < micro:
            order.append(("F", forward))
            forward += 1
        order.append(("B", backward))
        backward += 1
    return order


def run_pipeline(stage_model, stage, stages, inputs, targets, loss_fn, shape):
    """Forward and backward of every micro-batch through this stage; the loss on the last stage."""
    sends, saved, outputs, total = [], {}, {}, None
    for kind, i in one_f_one_b(stage, stages, len(inputs)):
        if kind == "F":
            x = inputs[i] if stage == 0 else torch.empty(shape)
            if stage > 0:
                dist.recv(x, stage - 1)
                x.requires_grad_(True)
            saved[i], y = x, stage_model(x)
            if stage == stages - 1:
                outputs[i] = loss_fn(y, targets[i]) / len(inputs)
                total = outputs[i].detach() + (0 if total is None else total)
            else:
                outputs[i] = y
                sends.append(dist.isend(y.detach(), stage + 1))
        else:
            if stage == stages - 1:
                outputs[i].backward()
            else:
                grad = torch.empty(shape)
                dist.recv(grad, stage + 1)
                outputs[i].backward(grad)
            if stage > 0:
                sends.append(dist.isend(saved[i].grad, stage - 1))
    for request in sends:
        request.wait()
    return total


def pp_matches_sequential(rank, world):
    """True if the pipelined loss and this stage's gradients match one process (world = 2)."""
    torch.manual_seed(0)
    layers = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
    x, y = torch.randn(8, 4), torch.randn(8, 1)
    whole = [p.detach().clone() for p in layers.parameters()]
    loss = nn.functional.mse_loss(layers(x), y)
    loss.backward()
    reference = [p.grad.clone() for p in layers.parameters()]
    for p, w in zip(layers.parameters(), whole, strict=True):
        p.grad, p.data = None, w
    stage_model = layers[:2] if rank == 0 else layers[2:]
    total = run_pipeline(stage_model, rank, world, list(x.chunk(4)), list(y.chunk(4)),
                         nn.functional.mse_loss, (2, 8))
    mine = reference[:2] if rank == 0 else reference[2:]
    grads_ok = all(torch.allclose(p.grad, g, atol=1e-6)
                   for p, g in zip(stage_model.parameters(), mine, strict=True))
    return grads_ok and (rank == 0 or torch.allclose(total, loss.detach(), atol=1e-6))
