"""fp16 with a loss scaler: the fast 16-bit path on GPUs without bf16, such as the free T4."""

from pathlib import Path

import torch

from omni.core.config import load_config
from omni.train.hooks import hooks_from_config
from omni.train.loop import NoScaler
from omni.train.precision import make_scaler, resolve_dtype
from omni.train.stages import pretrain

REPO = Path(__file__).resolve().parents[3]
SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.toml"


def test_auto_precision_is_fp32_on_a_cpu():
    assert resolve_dtype("auto", "cpu") == "fp32"
    assert resolve_dtype("fp16", "cpu") == "fp16"  # an explicit choice is kept


def test_only_fp16_gets_a_grad_scaler():
    assert isinstance(make_scaler("fp16"), torch.amp.GradScaler)
    assert isinstance(make_scaler("bf16"), NoScaler)
    assert isinstance(make_scaler("fp32"), NoScaler)


def test_scaling_keeps_a_gradient_that_fp16_would_round_to_zero():
    g = torch.tensor(1e-8)
    assert g.half().item() == 0.0
    assert abs((g * 65536).half().item() / 65536 - 1e-8) < 1e-10


def test_fp16_training_with_the_scaler_learns(tmp_path):
    sample = REPO / "data" / "samples" / "text" / "fineweb_edu_sample.txt"
    cfg = load_config(SMOKE, [f"run.out_dir={tmp_path}", f"data.path={sample}",
                              "data.max_bytes=100000", "model.vocab_size=300",
                              "precision.dtype=fp16", "train.max_steps=30", "eval.iters=2"])
    hooks = hooks_from_config(cfg, "cpu")
    assert isinstance(hooks.scaler, torch.amp.GradScaler)
    result = pretrain.run(cfg, hooks=hooks, device="cpu")
    assert result["final_loss"] < result["first_loss"]
