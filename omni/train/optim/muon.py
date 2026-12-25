# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch08_efficiency (see its README for the explanation)."""

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)  # tuned so five rounds pull values into about 0.7 to 1.1


def newton_schulz(g, steps=5, eps=1e-7):
    """Push every singular value of matrix g toward 1 (bf16 on a GPU, fp32 elsewhere)."""
    a, b, c = NS_COEFFS
    x = g.to(torch.bfloat16 if g.is_cuda else torch.float32)
    x = x / (x.norm() + eps)  # now every singular value is at most 1
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T  # work with the smaller of the two square products
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T if tall else x


class MuonAdamW(torch.optim.Optimizer):
    """Muon for groups with use_muon=True and AdamW for the rest, in one optimizer."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                 momentum=0.95, ns_steps=5):
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                        momentum=momentum, ns_steps=ns_steps, use_muon=False, lr_scale=1.0)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Update every parameter that has a gradient."""
        for group in self.param_groups:
            lr = group["lr"] * group["lr_scale"]
            update = self._muon if group["use_muon"] else self._adamw
            for p in group["params"]:
                if p.grad is not None:
                    update(p, self.state[p], group, lr)

    def _muon(self, p, state, group, lr):
        """Momentum, then orthogonalize, then a step scaled for the matrix shape."""
        buf = state.setdefault("momentum", torch.zeros_like(p))
        buf.mul_(group["momentum"]).add_(p.grad)
        g = p.grad.add(buf, alpha=group["momentum"])  # Nesterov: look one step ahead
        update = newton_schulz(g, group["ns_steps"]).to(p.dtype)
        scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
        p.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr * scale)

    def _adamw(self, p, state, group, lr):
        """The standard AdamW update, with bias correction."""
        if not state:
            state.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
        state["step"] += 1
        b1, b2 = group["betas"]
        state["exp_avg"].lerp_(p.grad, 1 - b1)
        state["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
        m_hat = state["exp_avg"] / (1 - b1 ** state["step"])
        v_hat = state["exp_avg_sq"] / (1 - b2 ** state["step"])
        p.mul_(1 - lr * group["weight_decay"])
        p.addcdiv_(m_hat, v_hat.sqrt().add_(group["eps"]), value=-lr)
