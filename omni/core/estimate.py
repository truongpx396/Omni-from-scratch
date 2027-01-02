"""Rough time, memory and cost estimates for a training config.

These are planning numbers, not promises. They use the usual rules of thumb:
- training costs about 6·N FLOPs per token (N = active parameters), plus an attention term
  of 12·layers·d_model·seq_len;
- inference costs about 2·N FLOPs per token, plus 4·layers·d_model·seq_len;
- a well-tuned run reaches a fraction of the GPU's peak speed (model FLOPs utilization, MFU).

Prices are approximate on-demand cloud prices in US$ per hour (checked 2026-12). Update them in
docs/hardware-and-cost.md and here together.
"""

from dataclasses import dataclass

from omni.core.config import Config


@dataclass(frozen=True)
class Hardware:
    """Peak speed, memory and price of one device type."""

    name: str
    peak_tflops: float  # dense bf16 (fp32 for the laptop CPU)
    memory_gb: float
    usd_per_hour: float
    mfu: float  # realistic fraction of peak for small models


HARDWARE = {
    "laptop-cpu": Hardware("laptop-cpu", 0.5, 16, 0.0, 0.3),
    # Free on Colab and Kaggle. No fast bf16, but fp16 tensor cores (65 TFLOPS peak) that the loop
    # uses with precision.dtype = "auto" or "fp16"; in fp32 the peak is only 8.1. Measured on a T4
    # (2027-01-01): 11-17% of the fp16 peak on the Chapter 05 and 06 full-size models.
    "t4-16gb": Hardware("t4-16gb", 65, 16, 0.0, 0.14),
    "rtx4090-24gb": Hardware("rtx4090-24gb", 165, 24, 0.40, 0.35),
    "a10g-24gb": Hardware("a10g-24gb", 125, 24, 1.00, 0.35),
    "l4-24gb": Hardware("l4-24gb", 121, 24, 0.80, 0.35),
    "a100-80gb": Hardware("a100-80gb", 312, 80, 1.80, 0.40),
    "h100-80gb": Hardware("h100-80gb", 989, 80, 2.50, 0.40),
}


def ffn_hidden(d_model: int, ffn: str) -> int:
    """Hidden width of the feed-forward block (SwiGLU uses 8/3·d, rounded to 64)."""
    if ffn == "swiglu":
        return int(round(8 * d_model / 3 / 64) * 64)
    return 4 * d_model


def param_counts(cfg: Config) -> tuple[int, int]:
    """Return (total, active) parameter counts of the configured transformer."""
    m = cfg.model
    d, layers = m.d_model, m.n_layers
    kv = m.n_kv_heads or m.n_heads
    attn = d * d + 2 * d * (d * kv // m.n_heads) + d * d  # q, k, v, out
    hidden = ffn_hidden(d, m.ffn)
    ffn = (3 if m.ffn == "swiglu" else 2) * d * hidden
    moe = m.moe if isinstance(m.moe, dict) else {}
    experts, top_k = (
        (moe.get("n_experts", 1), moe.get("top_k", 1)) if moe.get("enabled") else (1, 1)
    )
    embed = m.vocab_size * d
    total = embed + layers * (attn + experts * ffn)
    active = embed + layers * (attn + top_k * ffn)
    return total, active


def flops_per_token(cfg: Config, training: bool = True) -> float:
    """Approximate FLOPs to process one token."""
    _, active = param_counts(cfg)
    attn = cfg.model.n_layers * cfg.model.d_model * cfg.data.seq_len
    return 6 * active + 12 * attn if training else 2 * active + 4 * attn


def estimate(cfg: Config, hardware: str = "rtx4090-24gb") -> dict:
    """Estimate {'minutes', 'memory_gb', 'cost_usd', 'tokens', 'params_m'} for a training run."""
    hw = HARDWARE[hardware]
    total, _ = param_counts(cfg)
    tokens = cfg.train.max_steps * cfg.train.batch_tokens
    seconds = tokens * flops_per_token(cfg) / (hw.peak_tflops * 1e12 * hw.mfu)
    # Memory: fp32 weights + grads + two AdamW moments = 16 bytes per parameter, plus activations.
    micro_tokens = cfg.train.batch_tokens / max(1, cfg.train.grad_accum)
    act_layers = 1 if cfg.train.grad_checkpointing else cfg.model.n_layers
    act_bytes = 2 * 16 * cfg.model.d_model * act_layers * micro_tokens
    memory_gb = (16 * total + act_bytes) / 1e9
    return {
        "minutes": round(seconds / 60, 1),
        "memory_gb": round(memory_gb, 2),
        "cost_usd": round(seconds / 3600 * hw.usd_per_hour, 2),
        "tokens": tokens,
        "params_m": round(total / 1e6, 2),
    }
