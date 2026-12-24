"""Reference tests for Appendix A: the hand-checked numbers in the text are right."""

import torch


def test_matrix_product_by_hand():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert torch.equal(a @ a, torch.tensor([[7.0, 10.0], [15.0, 22.0]]))


def test_tinynet_has_33_parameters(chapter):
    net = chapter["TinyNet"]()
    assert sum(p.numel() for p in net.parameters()) == 33


def test_saved_weights_reload_exactly(chapter):
    assert chapter["same"] is True
