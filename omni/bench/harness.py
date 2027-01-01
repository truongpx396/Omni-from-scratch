# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch08_efficiency (see its README for the explanation)."""

import json
import time
from pathlib import Path

import torch

# The rest are for the ladder in section 12, which completes this file.
from omni.core.config import config_sha, load_config
from omni.core.device import DEVICE, capabilities
from omni.core.estimate import flops_per_token
from omni.core.seed import seed_everything
from omni.data.prepare_text import prepare_shards
from omni.data.text import TokenData
from omni.tokenizers.bpe import BPETokenizer
from omni.train.hooks import hooks_from_config
from omni.train.loop import batch_size, evaluate, train_step
from omni.train.precision import fast_bf16
from omni.train.schedules import lr_at


def sync(device):
    """Wait for queued GPU work to finish, so a timing is honest (does nothing on a CPU)."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def time_steps(step, n_steps, warmup=2, device=DEVICE):
    """Seconds per call of step(), over n_steps calls after `warmup` calls that are not timed."""
    for _ in range(warmup):
        step()
    sync(device)
    start = time.perf_counter()
    for _ in range(n_steps):
        step()
    sync(device)
    return (time.perf_counter() - start) / n_steps


def mfu(tokens_per_second, flops_per_token, peak_flops):
    """Model FLOPs utilization: the share of the device's peak speed spent on the model's math."""
    return tokens_per_second * flops_per_token / peak_flops


def matmul_flops(device=DEVICE, n=1024, repeats=10):
    """FLOPs per second of a large fp32 matrix multiply: a practical peak for this device."""
    a, b = torch.randn(n, n, device=device), torch.randn(n, n, device=device)
    return 2 * n**3 / time_steps(lambda: a @ b, repeats, warmup=2, device=device)


LADDER = [
    ("baseline (Chapter 05)", ["precision.attention=naive"]),
    ("+ fused attention", ["precision.attention=sdpa"]),
    ("+ bf16 autocast", ["precision.dtype=bf16"]),
    ("+ fused AdamW", ["optim.fused=true"]),
    ("+ torch.compile", ["precision.compile=true"]),
    ("+ Muon", ["optim.name=muon+adamw"]),
]


def skip_reason(overrides, device):
    """Why a rung cannot help on this device, or None if it can."""
    if "precision.dtype=bf16" in overrides and not fast_bf16(device):
        return "bf16 is slow on this device"
    can_compile = capabilities(torch.device(device)).compile_supported
    if "precision.compile=true" in overrides and not can_compile:
        return "torch.compile is not supported here"
    return None


def prepare_data(cfg):
    """Tokenize the first data.max_bytes of data.path into shards once; reuse them later."""
    out = Path(cfg.run.out_dir) / (cfg.run.name or "bench") / "data"
    if not (out / "meta.json").exists():
        raw = cfg.resolve(cfg.data.path).read_bytes()[: cfg.data.max_bytes]
        text = raw.decode("utf-8", errors="ignore")
        prepare_shards(text, BPETokenizer.train(text, cfg.model.vocab_size), out,
                       cfg.data.val_fraction)
    return TokenData(out)


def build_model(cfg):
    """Chapter 05's GPT for model.arch = gpt_classic, Chapter 06's model for gpt_modern."""
    if cfg.model.arch == "gpt_modern":
        from omni.nn.modern.model import ModernConfig, ModernGPT
        return ModernGPT(ModernConfig.from_config(cfg))
    from omni.nn.gpt import GPT, GPTConfig
    return GPT(GPTConfig.from_config(cfg))


def bench_config(cfg, data, device=DEVICE, warmup=2):
    """Train a fresh model for train.max_steps steps; return its speed and validation loss."""
    seed_everything(cfg.run.seed)
    cfg.model.vocab_size = data.meta["vocab_size"]
    hooks = hooks_from_config(cfg, device)
    model = hooks.compile_model(hooks.wrap_model(build_model(cfg).to(device)))
    opt, steps = hooks.build_optimizer(model, cfg), iter(range(cfg.train.max_steps))

    def step():
        """One training step at the scheduled learning rate."""
        lr = lr_at(next(steps), cfg.optim.lr, cfg.optim.warmup_steps, cfg.train.max_steps,
                   cfg.optim.schedule)
        for group in opt.param_groups:
            group["lr"] = lr
        train_step(model, opt, data, cfg, hooks, device)

    on_gpu = torch.device(device).type == "cuda"
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    seconds = time_steps(step, cfg.train.max_steps - warmup, warmup, device)
    tokens = batch_size(cfg) * cfg.data.seq_len * cfg.train.grad_accum / seconds
    return {"tokens_per_s": tokens, "flops_per_token": flops_per_token(cfg),
            "val_loss": evaluate(model, data, cfg, hooks, device),
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if on_gpu else None}


def run_ladder(config_path, overrides=(), data=None, device=DEVICE, ladder=LADDER, results=None):
    """Benchmark each rung on top of the earlier ones; reuse rows already saved in `results`."""
    rows, active = [], list(overrides)
    saved = {}
    if results and Path(results).exists():
        lines = Path(results).read_text(encoding="utf-8").splitlines()
        saved = {r["key"]: r for r in map(json.loads, lines) if r.get("key")}
    data = data or prepare_data(load_config(config_path, active))
    for name, rung in ladder:
        reason = skip_reason(rung, device)
        if reason:
            rows.append({"name": name, "skipped": reason})
            continue
        active += rung
        cfg = load_config(config_path, active)
        key = f"{config_sha(cfg)}:{device}"  # the exact settings of this rung
        rows.append(saved.get(key) or {"name": name, "key": key,
                                       **bench_config(cfg, data, device)})
        if results and key not in saved:  # save each finished rung at once
            Path(results).parent.mkdir(parents=True, exist_ok=True)
            with open(results, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")
    return rows


def format_table(rows):
    """A Markdown table: speed, speed-up over the first row, validation loss, peak GPU memory."""
    lines = ["| Rung | Tokens/s | Speed-up | Val loss | Peak memory |", "|---|---|---|---|---|"]
    base = rows[0]["tokens_per_s"]
    for r in rows:
        if "skipped" in r:
            lines.append(f"| {r['name']} | skipped: {r['skipped']} | | | |")
            continue
        memory = f"{r['peak_gb']:.1f} GB" if r.get("peak_gb") is not None else "n/a"
        lines.append(f"| {r['name']} | {r['tokens_per_s']:,.0f} | "
                     f"{r['tokens_per_s'] / base:.2f}x | {r['val_loss']:.3f} | {memory} |")
    return "\n".join(lines)
