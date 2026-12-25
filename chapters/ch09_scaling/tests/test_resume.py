"""A stopped sweep continues: saved rows are reused, changed settings are redone."""

import json
from pathlib import Path

import numpy as np
import pytest

from omni.core.config import load_config
from omni.data.text import TokenData
from omni.scaling import sweep

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.toml"


@pytest.fixture
def data(tmp_path):
    """A tiny token dataset: a repeating sequence of 50 tokens."""
    tokens = np.tile(np.arange(50, dtype=np.uint16), 200)
    tokens.tofile(tmp_path / "train.bin")
    tokens[:2000].tofile(tmp_path / "val.bin")
    meta = {"vocab_size": 64, "train_tokens": tokens.size, "val_tokens": 2000}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return TokenData(tmp_path)


def test_rerun_reuses_saved_rows_and_redoes_changed_ones(tmp_path, data, monkeypatch):
    cfg = load_config(SMOKE, ["sweep.widths=[32, 48]", "eval.iters=2"])
    out = tmp_path / "sweep.jsonl"
    first = sweep.run_sweep(cfg, data, out)
    assert [r["d_model"] for r in first] == [32, 48]
    assert (tmp_path / "d32" / "checkpoints" / "last" / "model.safetensors").exists()

    def no_training(*args, **kwargs):
        """Fail if the sweep trains anything."""
        raise AssertionError("a saved point was trained again")

    monkeypatch.setattr(sweep, "run_point", no_training)
    assert sweep.run_sweep(cfg, data, out) == first  # nothing to do

    monkeypatch.undo()
    changed = load_config(SMOKE, ["sweep.widths=[32, 48]", "eval.iters=2",
                                  "sweep.tokens_per_param=2"])
    again = sweep.run_sweep(changed, data, out)
    assert [r["tokens"] for r in again] != [r["tokens"] for r in first]  # both points redone
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2  # stale rows were dropped


def test_point_with_a_finished_checkpoint_still_reports_a_loss(tmp_path, data):
    cfg = load_config(SMOKE, ["eval.iters=2"])
    first = sweep.run_point(cfg, data, 32, run_dir=tmp_path / "d32")
    again = sweep.run_point(cfg, data, 32, run_dir=tmp_path / "d32")  # nothing left to train
    assert again["val_loss"] == pytest.approx(first["val_loss"], rel=0.2)
    assert again["settings"] == first["settings"]
