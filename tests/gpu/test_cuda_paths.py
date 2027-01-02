"""Code paths that only a real CUDA GPU exercises. CI has no GPU; the weekly Kaggle job runs these.

Run them yourself on any CUDA machine with: uv run pytest -m gpu
"""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]

REPO = Path(__file__).resolve().parents[2]
CH08_SMOKE = REPO / "chapters" / "ch08_efficiency" / "configs" / "smoke.toml"


def test_bf16_counts_as_fast_only_with_native_support():
    from omni.core.device import capabilities
    from omni.train.precision import fast_bf16

    native = torch.cuda.get_device_capability()[0] >= 8
    assert fast_bf16("cuda") is native
    assert capabilities(torch.device("cuda")).bf16 is native


def test_fused_attention_matches_naive_on_the_gpu():
    from omni.nn.attention import attention, causal_mask

    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float16) for _ in range(3))
    fused = F.scaled_dot_product_attention(q, k, v, is_causal=True).float()
    naive = attention(q.float(), k.float(), v.float(), causal_mask(128, "cuda"))
    assert (fused - naive).abs().max() < 1e-2  # fp16 keeps about 3 significant digits


def test_newton_schulz_runs_in_bf16_on_the_gpu():
    from omni.train.optim.muon import newton_schulz

    g = torch.randn(256, 64, device="cuda")
    s = torch.linalg.svdvals(newton_schulz(g).float())
    assert s.min() > 0.6 and s.max() < 1.25


def test_pretrain_stage_trains_on_the_gpu(tmp_path):
    from omni.core.config import load_config
    from omni.train.hooks import hooks_from_config
    from omni.train.stages import pretrain

    sample = REPO / "data" / "samples" / "text" / "fineweb_edu_sample.txt"
    cfg = load_config(
        CH08_SMOKE,
        [
            f"run.out_dir={tmp_path}",
            f"data.path={sample}",
            "data.max_bytes=100000",
            "model.vocab_size=300",
            "train.max_steps=20",
            "eval.iters=2",
        ],
    )
    result = pretrain.run(cfg, hooks=hooks_from_config(cfg, "cuda"), device="cuda")
    assert result["final_loss"] < result["first_loss"]


def test_auto_precision_trains_with_fp16_or_bf16_on_the_gpu(tmp_path):
    """On a T4 "auto" means fp16 with a loss scaler; on Ampere or newer it means bf16."""
    from omni.core.config import load_config
    from omni.train.hooks import hooks_from_config
    from omni.train.precision import fast_bf16, resolve_dtype
    from omni.train.stages import pretrain

    expected = "bf16" if fast_bf16("cuda") else "fp16"
    assert resolve_dtype("auto", "cuda") == expected
    sample = REPO / "data" / "samples" / "text" / "fineweb_edu_sample.txt"
    cfg = load_config(
        CH08_SMOKE,
        [
            f"run.out_dir={tmp_path}",
            f"data.path={sample}",
            "data.max_bytes=100000",
            "model.vocab_size=300",
            "precision.dtype=auto",
            "train.max_steps=20",
            "eval.iters=2",
        ],
    )
    hooks = hooks_from_config(cfg, "cuda")
    assert isinstance(hooks.scaler, torch.amp.GradScaler) is (expected == "fp16")
    result = pretrain.run(cfg, hooks=hooks, device="cuda")
    assert result["final_loss"] < result["first_loss"]


def test_benchmark_reports_gpu_memory_and_skips_bf16_only_where_slow(tmp_path):
    from omni.bench.harness import LADDER, run_ladder
    from omni.train.precision import fast_bf16

    rows = run_ladder(
        CH08_SMOKE,
        [
            f"run.out_dir={tmp_path}",
            "data.max_bytes=200000",
            "model.vocab_size=300",
            "train.max_steps=5",
        ],
        device="cuda",
        ladder=LADDER[:3],
    )
    assert rows[0]["peak_gb"] > 0
    assert ("skipped" in rows[2]) is not fast_bf16("cuda")


def test_compile_matches_eager_on_the_gpu():
    from omni.nn.gpt import GPT, GPTConfig

    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, seq_len=32, d_model=64, n_layers=2, n_heads=4)).cuda()
    x = torch.randint(0, 64, (4, 32), device="cuda")
    eager = model(x, x)[1].item()
    try:
        model.compile()
        compiled = model(x, x)[1].item()
    except Exception as exc:  # older GPUs may lack a compiler backend
        pytest.skip(f"torch.compile could not run on this GPU: {exc.__class__.__name__}")
    assert abs(eager - compiled) < 1e-3
