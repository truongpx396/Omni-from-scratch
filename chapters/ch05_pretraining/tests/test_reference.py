"""Reference tests: learning-rate schedules and the validation loss, against hand values."""

import math

import pytest
import torch
import torch.nn.functional as F

from omni.train.loop import evaluate
from omni.train.schedules import lr_at

# warmup 10 steps, 110 steps in total, peak 1.0, floor 0.1


@pytest.mark.parametrize("step, expected", [
    (0, 0.1),     # warmup: (step + 1) / warmup
    (9, 1.0),     # end of warmup
    (10, 1.0),    # cosine starts at the peak
    (60, 0.55),   # halfway: 0.1 + 0.9 * (1 + cos(pi/2)) / 2
    (110, 0.1),   # the end: the floor
])
def test_cosine_schedule(step, expected):
    assert lr_at(step, 1.0, 10, 110, "cosine") == pytest.approx(expected)


@pytest.mark.parametrize("step, expected", [
    (5, 0.6),     # warmup
    (50, 1.0),    # stable phase
    (88, 1.0),    # decay starts at 80% of the steps
    (99, 0.55),   # halfway through the decay: 1 - 0.5 * 0.9
    (110, 0.1),   # the floor
])
def test_wsd_schedule(step, expected):
    assert lr_at(step, 1.0, 10, 110, "wsd") == pytest.approx(expected)


def test_constant_schedule():
    assert lr_at(50, 0.3, 10, 110, "constant") == pytest.approx(0.3)


def test_validation_loss_is_the_per_token_mean(tiny):
    """evaluate() averages cross-entropy over every token of every batch."""
    torch.manual_seed(1)
    batches = [tiny["data"].get_batch("val", 4, 16) for _ in range(2)]

    class Fixed:
        """A data source that hands out the two fixed batches in turn."""

        def __init__(self):
            self.calls = 0

        def get_batch(self, split, batch_size, seq_len, device="cpu"):
            """Return the next fixed batch."""
            self.calls += 1
            return batches[(self.calls - 1) % 2]

    model = tiny["model"].eval()
    with torch.no_grad():
        per_token = [F.cross_entropy(model(x)[0].flatten(0, 1), y.flatten(), reduction="none")
                     for x, y in batches]
    expected = torch.cat(per_token).mean().item()
    assert evaluate(model, Fixed(), tiny["cfg"]) == pytest.approx(expected, rel=1e-6)
    assert not math.isnan(expected)
