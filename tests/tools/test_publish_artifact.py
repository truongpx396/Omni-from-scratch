"""Tests for tools/publish_artifact.py: fill a manifest entry, then fetch and load it back."""

import tomllib

import publish_artifact
import pytest
import torch

from omni.core.checkpoint import load_checkpoint, save_checkpoint
from omni.core.config import Config, config_sha, load_config

MANIFEST = """\
# Boundary artifacts (a test copy). This comment must survive.

[[artifact]]
id = "demo/base"
kind = "checkpoint"
produced_by = "ch99"
description = "A tiny demo model"
license = "Apache-2.0"
status = "pending"
publish_task = "T999"
urls = []
files = []

[[artifact]]
id = "demo/other"
kind = "dataset"
produced_by = "ch98"
description = "Untouched"
license = "CC0-1.0"
status = "pending"
urls = []
files = []
"""


@pytest.fixture
def checkpoint(tmp_path):
    """A real checkpoint folder: weights, optimizer and RNG state, resolved config."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.randn(2, 4)).sum().backward()
    opt.step()
    cfg = Config()
    cfg.run.seed = 0
    return save_checkpoint(tmp_path / "run" / "last", model, opt, step=7, config=cfg)


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "manifest.toml"
    path.write_text(MANIFEST, encoding="utf-8")
    return path


def cfg_of(folder):
    return load_config(folder / "config.resolved.toml")


def entries(path):
    return {a["id"]: a for a in tomllib.loads(path.read_text(encoding="utf-8"))["artifact"]}


def test_publish_fills_only_its_own_entry(checkpoint, manifest):
    publish_artifact.publish(
        "demo/base",
        checkpoint,
        ["hf://org/demo"],
        "sample@v1",
        manifest=manifest,
        today="2027-01-02",
    )
    found = entries(manifest)
    base = found["demo/base"]
    assert base["status"] == "published" and base["published"] == "2027-01-02"
    assert base["urls"] == ["hf://org/demo"] and base["data_version"] == "sample@v1"
    names = [f["name"] for f in base["files"]]
    assert names == ["config.resolved.toml", "model.safetensors", "state.json"]
    model_file = next(f for f in base["files"] if f["name"] == "model.safetensors")
    assert model_file["sha256"] == publish_artifact.sha256(checkpoint / "model.safetensors")
    assert base["config_sha"] == config_sha(cfg_of(checkpoint)) and base["publish_task"] == "T999"
    assert found["demo/other"]["status"] == "pending"  # the other entry is unchanged
    assert manifest.read_text(encoding="utf-8").startswith("# Boundary artifacts (a test copy).")


def test_optimizer_state_is_published_only_when_asked(checkpoint, manifest):
    publish_artifact.publish(
        "demo/base", checkpoint, ["hf://org/demo"], manifest=manifest, with_optimizer_state=True
    )
    names = [f["name"] for f in entries(manifest)["demo/base"]["files"]]
    assert "state.safetensors" in names


def test_published_weights_download_verify_and_load(checkpoint, manifest, tmp_path):
    """file:// stands in for the Hub: fetch checks every SHA-256, and the weights load."""
    publish_artifact.publish("demo/base", checkpoint, [checkpoint.as_uri()], manifest=manifest)
    folder = publish_artifact.verify("demo/base", manifest)
    assert not (folder / "state.safetensors").exists()
    model = torch.nn.Linear(4, 3)
    info = load_checkpoint(folder, model, restore_rng=True)  # no RNG state: skipped, not an error
    assert info["step"] == 7
    original = torch.nn.Linear(4, 3)
    load_checkpoint(checkpoint, original, restore_rng=False)
    assert torch.equal(model.weight, original.weight)
    with pytest.raises(FileNotFoundError, match="cannot resume"):
        load_checkpoint(folder, model, torch.optim.AdamW(model.parameters()))


def test_pickle_files_are_refused(checkpoint, manifest):
    (checkpoint / "weights.pt").write_bytes(b"not allowed")
    with pytest.raises(SystemExit, match="pickle"):
        publish_artifact.publish("demo/base", checkpoint, ["hf://org/demo"], manifest=manifest)
    assert entries(manifest)["demo/base"]["status"] == "pending"  # nothing was written


def test_unknown_artifact_lists_the_pending_ones(checkpoint, manifest):
    with pytest.raises(SystemExit, match="demo/other"):
        publish_artifact.publish("nope/none", checkpoint, ["hf://org/demo"], manifest=manifest)


def test_the_real_manifest_keeps_its_comments_and_entries(checkpoint, tmp_path):
    """Publishing into a copy of artifacts/manifest.toml changes one entry and nothing else."""
    copy = tmp_path / "real.toml"
    text = publish_artifact.MANIFEST.read_text(encoding="utf-8")
    copy.write_text(text, encoding="utf-8")
    before = entries(copy)
    publish_artifact.publish("ch06/modern-base", checkpoint, ["hf://org/x"], manifest=copy)
    after = entries(copy)
    assert after.keys() == before.keys()
    assert {k for k in after if after[k] != before[k]} == {"ch06/modern-base"}
    assert (
        copy.read_text(encoding="utf-8").split("[[artifact]]")[0] == text.split("[[artifact]]")[0]
    )
