"""Tests for omni.core.checkpoint (task T012)."""

from pathlib import Path

import torch
import torch.nn as nn

from omni.core.checkpoint import load_checkpoint, save_checkpoint
from omni.core.config import load_config


def tiny_model(seed: int) -> nn.Module:
    """A small MLP with tied input/output weights, to exercise shared tensors."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 8))
    return model


def train_steps(model, optimizer, scheduler, start, stop):
    """Train on fresh random batches drawn from the global RNG; return the last loss."""
    loss = None
    for _ in range(start, stop):
        x = torch.randn(4, 8)
        loss = ((model(x) - x) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return loss.item()


def make_optim(model):
    """AdamW plus a step schedule, so both states must be restored."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    return opt, sched


def test_round_trip_model_weights(tmp_path):
    model = tiny_model(0)
    save_checkpoint(tmp_path / "ckpt", model, step=3)
    other = tiny_model(1)
    meta = load_checkpoint(tmp_path / "ckpt", other)
    assert meta["step"] == 3
    for a, b in zip(model.state_dict().values(), other.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert (tmp_path / "ckpt" / "model.safetensors").exists()
    assert not list((tmp_path / "ckpt").glob("*.pt"))  # no pickle files


def test_tied_weights_are_supported(tmp_path):
    emb = nn.Embedding(10, 4)
    head = nn.Linear(4, 10, bias=False)
    head.weight = emb.weight  # weight tying, as in GPT models
    model = nn.ModuleDict({"emb": emb, "head": head})
    save_checkpoint(tmp_path / "ckpt", model)
    fresh = nn.ModuleDict({"emb": nn.Embedding(10, 4), "head": nn.Linear(4, 10, bias=False)})
    fresh["head"].weight = fresh["emb"].weight
    load_checkpoint(tmp_path / "ckpt", fresh)
    assert torch.equal(fresh["emb"].weight, emb.weight)


def test_config_written_next_to_checkpoint(tmp_path):
    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text("[run]\nseed = 3\n", encoding="utf-8")
    save_checkpoint(tmp_path / "ckpt", tiny_model(0), config=load_config(cfg_path))
    assert (tmp_path / "ckpt" / "config.resolved.toml").exists()


def test_resume_gives_identical_loss(tmp_path: Path):
    # Uninterrupted: 20 steps.
    torch.manual_seed(123)
    model = tiny_model(0)
    opt, sched = make_optim(model)
    torch.manual_seed(999)
    full = train_steps(model, opt, sched, 0, 20)

    # Interrupted: 10 steps, save, then resume into fresh objects for 10 more.
    model = tiny_model(0)
    opt, sched = make_optim(model)
    torch.manual_seed(999)
    train_steps(model, opt, sched, 0, 10)
    save_checkpoint(tmp_path / "ckpt", model, opt, sched, step=10)

    torch.manual_seed(42)  # scramble the RNG; resume must restore it
    model2 = tiny_model(7)
    opt2, sched2 = make_optim(model2)
    meta = load_checkpoint(tmp_path / "ckpt", model2, opt2, sched2)
    resumed = train_steps(model2, opt2, sched2, meta["step"], 20)

    assert resumed == full


def test_save_is_atomic_and_keeps_extra_files(tmp_path: Path):
    """A second save replaces the folder in one swap and carries over files such as a tokenizer."""
    from omni.core.checkpoint import find_checkpoint

    model = torch.nn.Linear(3, 2)
    last = tmp_path / "checkpoints" / "last"
    save_checkpoint(last, model, step=1)
    (last / "tokenizer.json").write_text("{}", encoding="utf-8")
    save_checkpoint(last, model, step=2)
    assert (last / "tokenizer.json").exists()
    assert sorted(p.name for p in last.parent.iterdir()) == ["last"]  # no .tmp or .old left
    assert find_checkpoint(last) == last


def test_interrupted_save_leaves_a_loadable_checkpoint(tmp_path: Path):
    """If a run dies between the two renames, the `.old` folder is found and loaded."""
    from omni.core.checkpoint import find_checkpoint

    model = torch.nn.Linear(3, 2)
    last = tmp_path / "last"
    save_checkpoint(last, model, step=7)
    last.rename(tmp_path / "last.old")  # the moment after the first rename
    (tmp_path / "last.tmp").mkdir()  # a half-written new checkpoint
    assert find_checkpoint(last) == tmp_path / "last.old"
    assert load_checkpoint(last, torch.nn.Linear(3, 2))["step"] == 7
    assert find_checkpoint(tmp_path / "missing") is None
