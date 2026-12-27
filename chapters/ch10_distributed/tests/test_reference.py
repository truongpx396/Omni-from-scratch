"""Reference checks for Chapter 10 that need no extra processes: schedules, softmax merging, hooks."""

import pytest
import torch

from omni.cli import main as cli
from omni.core.config import Config
from omni.core.errors import ConfigError
from omni.train.distributed.cp import merge
from omni.train.distributed.launch import distributed_hooks
from omni.train.distributed.pp import one_f_one_b
from omni.train.loop import TrainHooks


@pytest.mark.parametrize(("stages", "micro"), [(2, 4), (4, 8), (3, 2)])
def test_one_f_one_b_runs_every_micro_batch_once_and_forward_first(stages, micro):
    for stage in range(stages):
        order = one_f_one_b(stage, stages, micro)
        assert sorted(order) == sorted([("F", i) for i in range(micro)] +
                                       [("B", i) for i in range(micro)])
        assert all(order.index(("F", i)) < order.index(("B", i)) for i in range(micro))
        in_flight = max(sum(1 for k, i in order[:n] if k == "F") -
                        sum(1 for k, i in order[:n] if k == "B") for n in range(len(order) + 1))
        assert in_flight <= stages - stage  # 1F1B keeps few micro-batches' activations alive


def test_online_softmax_merge_equals_one_softmax():
    torch.manual_seed(0)
    scores, values = torch.randn(2, 3, 10), torch.randn(2, 10, 4)
    out, lse = torch.zeros(2, 3, 4), torch.full((2, 3), -float("inf"))
    for part in (slice(0, 4), slice(4, 7), slice(7, 10)):
        out, lse = merge(out, lse, scores[..., part], values[:, part])
    assert torch.allclose(out, torch.softmax(scores, -1) @ values, atol=1e-6)
    assert torch.allclose(lse, torch.logsumexp(scores, -1))


def test_distributed_hooks_leave_single_unchanged_and_refuse_unknown_strategies():
    cfg, base = Config(), TrainHooks()
    assert distributed_hooks(cfg, base) is base
    cfg.parallel.strategy = "fsdp+ep"
    with pytest.raises(ConfigError, match="not available"):
        distributed_hooks(cfg, base)


def test_a_parallel_config_without_ranks_explains_how_to_start(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text('[run]\nseed = 0\n[parallel]\nstrategy = "ddp"\n', encoding="utf-8")
    assert cli.main(["train", "pretrain", "--config", str(path)]) == 2
    assert "--simulate" in capsys.readouterr().err
