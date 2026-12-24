"""GENERATED from appendix/A_pytorch_primer/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def main(argv=None):
    """Train a tiny network to add two numbers; print the final loss and one prediction."""
    import argparse

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from omni.core.config import load_config
    from omni.core.seed import seed_everything

    parser = argparse.ArgumentParser(description="Appendix A: PyTorch primer")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.run.seed)
    net = nn.Sequential(nn.Linear(2, cfg.model.d_model), nn.ReLU(), nn.Linear(cfg.model.d_model, 1))
    x = torch.randn(256, 2)
    loader = DataLoader(TensorDataset(x, x.sum(1, keepdim=True)), batch_size=32, shuffle=True)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.optim.lr)
    for _ in range(cfg.train.max_steps):
        for xb, yb in loader:
            loss = ((net(xb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(f"final loss: {loss.item():.4f}   1 + 2 = {net(torch.tensor([[1.0, 2.0]])).item():.2f}")


if __name__ == "__main__":
    main()
