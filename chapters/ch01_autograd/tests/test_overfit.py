"""Overfit test: a small torch MLP must memorize 8 samples (the "overfit one batch" habit)."""

import torch


def test_torch_mlp_memorizes_eight_samples(chapter):
    torch.manual_seed(0)
    x = torch.randn(8, 2)
    y = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
    model = chapter["make_mlp"](n_in=2, hidden=32, n_layers=2, n_out=2)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(500):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.01


def test_value_mlp_loss_goes_down(chapter):
    """The from-scratch training loop in section 8 really reduces the loss."""
    losses = chapter["value_losses"]
    assert losses[-1] < 0.1 * losses[0]
