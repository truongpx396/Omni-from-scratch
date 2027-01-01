# GENERATED from chapters/ch19_imagegen/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch19_imagegen (see its README for the explanation)."""

import torch
import torch.nn.functional as F


def flow_loss(velocity_fn, x1, cond=None):
    """Flow-matching loss for data x1 (B, ...): predict x1 - x0 at a random point of the line."""
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device)
    tt = t.view(-1, *[1] * (x1.dim() - 1))
    xt = (1 - tt) * x0 + tt * x1
    v = velocity_fn(xt, t) if cond is None else velocity_fn(xt, t, cond)
    return F.mse_loss(v, x1 - x0)


@torch.no_grad()
def euler_sample(velocity_fn, shape, steps=20, generator=None, device=None):
    """Follow the velocity from noise (t = 0) to data (t = 1) in equal steps, on `device`."""
    x = torch.randn(shape, generator=generator)  # a seeded CPU generator gives the same noise
    x = x.to(device) if device is not None else x
    for i in range(steps):
        t = torch.full((shape[0],), i / steps, device=x.device)
        x = x + velocity_fn(x, t) / steps
    return x


def guided(v_cond, v_none, scale):
    """Classifier-free guidance: v_none + scale * (v_cond - v_none)."""
    return v_none + scale * (v_cond - v_none)


@torch.no_grad()
def generate_images(model, ids, steps=20, cfg_scale=3.0, generator=None):
    """Caption ids (B, T) -> images (B, 64, 64, 3) uint8, with guided Euler sampling."""
    device = next(model.parameters()).device  # the captions go where the model is
    cond = model.condition(ids.to(device))
    none = model.head.null.expand_as(cond)
    shape = (len(ids), model.head.pos.shape[0], model.head.inp.in_features)

    def velocity(x, t):
        """Guided velocity at x, t."""
        return guided(model.head(x, t, cond), model.head(x, t, none), cfg_scale)

    latents = euler_sample(velocity, shape, steps, generator, device)
    side = int(shape[1] ** 0.5)
    images = model.vae.decode(latents.transpose(1, 2).reshape(len(ids), -1, side, side)
                              * model.scale)
    return ((images.permute(0, 2, 3, 1) + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()


def training_flops(params, tokens_per_example, examples):
    """About 6 floating-point operations per parameter per token read."""
    return 6 * params * tokens_per_example * examples
