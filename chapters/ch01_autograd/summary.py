"""GENERATED from chapters/ch01_autograd/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

import math

import torch
import torch.nn as nn


def make_mlp(n_in, hidden, n_layers, n_out):
    """A tensor MLP: n_layers hidden layers of width `hidden`, each followed by tanh."""
    layers, width = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(width, hidden), nn.Tanh()]
        width = hidden
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


def make_spirals(n, seed=0):
    """n points on two interleaved spirals in 2-D, labelled 0 and 1."""
    g = torch.Generator().manual_seed(seed)
    t = torch.rand(n, generator=g) * 3 * math.pi
    label = torch.randint(0, 2, (n,), generator=g)
    sign = 1 - 2 * label.float()
    xy = torch.stack([t * torch.cos(t) * sign, t * torch.sin(t) * sign], dim=1) / 10
    return xy + 0.02 * torch.randn(n, 2, generator=g), label


def main(argv=None):
    """Train an MLP on two spirals at the sizes in a config file; print loss and accuracy."""
    import argparse

    from omni.core.config import load_config
    from omni.core.seed import seed_everything

    parser = argparse.ArgumentParser(description="Chapter 01: tensors, autograd, training loop")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.run.seed)
    x, y = make_spirals(cfg.train.batch_size, seed=cfg.run.seed)
    model = make_mlp(2, cfg.model.d_model, cfg.model.n_layers, 2)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.optim.lr)
    for step in range(cfg.train.max_steps + 1):
        loss = nn.functional.cross_entropy(model(x), y)
        if step % cfg.log.every_steps == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}")
        opt.zero_grad()
        loss.backward()
        opt.step()
    accuracy = (model(x).argmax(dim=1) == y).float().mean().item()
    print(f"start loss should be near ln(2) = {math.log(2):.4f}; accuracy: {accuracy:.3f}")


if __name__ == "__main__":
    main()
