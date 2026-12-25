"""Hook checks for Chapter 10: `distributed_hooks` with Chapter 05's unchanged loop."""

import pytest
import torch

from omni.core.config import Config
from omni.train.distributed.launch import distributed_hooks, loop_matches_single, simulate
from omni.train.hooks import hooks_from_config


def test_single_is_identical_to_hooks_from_config():
    cfg = Config()
    base = hooks_from_config(cfg, "cpu")
    assert distributed_hooks(cfg, base) is base
    model = torch.nn.Linear(2, 2)
    assert distributed_hooks(cfg, base).wrap_model(model) is model


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_two_process_training_gives_the_single_process_loss(strategy):
    assert all(simulate(loop_matches_single, 2, strategy))
