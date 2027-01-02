# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 08: Efficiency on one GPU
#
# **In one sentence:** you will measure where training time goes, then switch on proven speed-ups
# one at a time and keep only those that pay.
#
# **Everyday analogy:** a cyclist who wants to go faster first times each part of the route. Only
# then do they fix the slowest part, and they time the route again.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Measure and profile] --> B[Fused attention]
#     B --> C[bf16 numbers]
#     C --> D[Fused optimizer]
#     D --> E[torch.compile]
#     E --> F[Muon optimizer]
#     F --> G[Benchmark table]
#     classDef measure fill:#fff3bf,stroke:#f9a825
#     classDef step fill:#dbe9ff,stroke:#1565c0
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A measure
#     class B,C,D,E,F step
#     class G out
# ```
#
# Each speed-up is a switch in the config. A small benchmark tool turns them on one after another
# and prints a table: speed, speed-up, validation loss and peak GPU memory. A speed-up only counts if the loss stays
# equal or gets better.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | profile a training step, compute the model's share of peak speed, and add fused attention, bf16, a fused optimizer, `torch.compile`, gradient checkpointing, Muon and data prefetching |
# | **You need** | Chapter 05 (the training loop) and Chapter 06 (the modern model) |
# | **Reading time** | about 90 minutes |
# | **Compute** | about 3 minutes on a laptop CPU. Full benchmark: about 30 minutes on one 24 GB GPU. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We tokenize the first megabyte of the sample and take one fixed batch. Timing the same batch
# again and again keeps the comparison fair.

# %%
import contextlib
import os
import time
from dataclasses import replace
from pathlib import Path

import torch

from omni.core.device import DEVICE, capabilities
from omni.data.prepare_text import prepare_shards
from omni.data.text import TokenData
from omni.nn.gpt import GPT, GPTConfig
from omni.tokenizers.bpe import BPETokenizer

torch.manual_seed(0)
SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
WORK = Path("../../runs/ch08-notebook")
text = Path("../../data/samples/text/fineweb_edu_sample.txt").read_text(encoding="utf-8")
tok = BPETokenizer.train(text[:1_000_000], vocab_size=1024)
prepare_shards(text[:1_000_000], tok, WORK / "data", val_fraction=0.05)
data = TokenData(WORK / "data")
CFG = GPTConfig(vocab_size=tok.vocab_size, seq_len=128, d_model=128, n_layers=4, n_heads=4)
x, y = data.get_batch("train", 16, 128)
CAN_COMPILE = capabilities(torch.device(DEVICE)).compile_supported

# %% [markdown]
# ## 1. Measure first
#
# Guessing where time goes is usually wrong. So we measure. Two details make timings honest:
#
# - **warm-up:** the first steps are slow, because memory is set up and code is compiled. We skip
#   them.
# - **synchronize:** a GPU runs work in the background. Python's clock must wait for it to finish.
#
# This becomes the first part of `omni/bench/harness.py`.

# %% tags=["export=omni/bench/harness.py"]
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

# %% [markdown]
# A small helper builds one training step on our fixed batch, and reports tokens per second.

# %%
from omni.bench.harness import time_steps


def make_step(model, opt, autocast=contextlib.nullcontext):
    """Return a function that runs one training step on the fixed batch (x, y)."""
    def step():
        """Forward, backward and one optimizer update."""
        with autocast():
            loss = model(x, y)[1]
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return step


def speed(model, opt=None, autocast=contextlib.nullcontext, n=20):
    """Training tokens per second of `model` on the fixed batch."""
    opt = opt or torch.optim.AdamW(model.parameters(), lr=1e-3)
    return x.numel() / time_steps(make_step(model, opt, autocast), 3 if SMOKE else n)


torch.manual_seed(0)
print(f"baseline: {speed(GPT(CFG).to(DEVICE)):,.0f} tokens/s")

# %% [markdown]
# **Expected output** (timings depend on your machine)
#
# ```text
# baseline: 94,000 tokens/s
# ```

# %% [markdown]
# ## 2. Profile: which operations take the time?
#
# A **profiler** records every operation in a few steps, with its time. Sort by time, and the top
# rows tell you what to fix. PyTorch's profiler can also save a timeline. Open it at
# [ui.perfetto.dev](https://ui.perfetto.dev) to see each step as colored bars.

# %%
from torch.profiler import ProfilerActivity, profile

torch.manual_seed(0)
model = GPT(CFG).to(DEVICE)
step = make_step(model, torch.optim.AdamW(model.parameters(), lr=1e-3))
step()  # warm up outside the recording
ON_GPU = DEVICE == "cuda"  # on a GPU, record and rank the GPU's own time
with profile(activities=[ProfilerActivity.CPU] + [ProfilerActivity.CUDA] * ON_GPU) as prof:
    for _ in range(3):
        step()
prof.export_chrome_trace(str(WORK / "trace.json"))
busy = (lambda e: e.self_device_time_total) if ON_GPU else (lambda e: e.self_cpu_time_total)
for e in sorted(prof.key_averages(), key=busy, reverse=True)[:5]:
    print(f"{e.key.removeprefix('aten::'):52s} {busy(e) / 1e3:5.1f} ms  x{e.count}")

# %% [markdown]
# **Expected output** (names and times vary by machine)
#
# ```text
# mm                                                    12.2 ms  x105
# gelu_backward                                          7.3 ms  x12
# _scaled_dot_product_flash_attention_for_cpu_backward   6.3 ms  x12
# addmm                                                  5.4 ms  x48
# _scaled_dot_product_flash_attention_for_cpu            3.7 ms  x12
# ```
#
# Matrix multiplies (`mm`, `addmm`) and attention dominate, as they should. If a data loader or a copy
# were at the top, that would be the first thing to fix.

# %% [markdown]
# ## 3. How close are we to the hardware's limit?
#
# Training costs about 6 floating-point operations (FLOPs) per parameter per token. Divide the
# FLOPs we do per second by the device's peak, and you get **model FLOPs utilization (MFU)**. Good
# GPU runs reach 30% to 50%.
#
# **By hand:** a 100M-parameter model needs 6 × 100M = 600M FLOPs per token. At 100,000 tokens
# per second that is 6 × 10¹³ FLOPs per second. A GPU with a peak of 165 × 10¹² gives an MFU of
# 6 / 16.5 ≈ 36%.

# Where do you find the peak? GPU makers publish it. For a laptop, time one big matrix multiply:
# that is about the fastest work the chip does, so it makes a practical peak.

# %% tags=["export=omni/bench/harness.py"]
def mfu(tokens_per_second, flops_per_token, peak_flops):
    """Model FLOPs utilization: the share of the device's peak speed spent on the model's math."""
    return tokens_per_second * flops_per_token / peak_flops


def matmul_flops(device=DEVICE, n=1024, repeats=10):
    """FLOPs per second of a large fp32 matrix multiply: a practical peak for this device."""
    a, b = torch.randn(n, n, device=device), torch.randn(n, n, device=device)
    return 2 * n**3 / time_steps(lambda: a @ b, repeats, warmup=2, device=device)

# %% [markdown]
# Check the hand example, then measure our model against this machine's practical peak.

# %%
from omni.bench.harness import matmul_flops, mfu
from omni.nn.gpt import flops_per_token

print(f"hand example: {mfu(100_000, 6 * 100e6, 165e12):.0%}")
peak = matmul_flops()
torch.manual_seed(0)
tps = speed(GPT(CFG).to(DEVICE))
share = mfu(tps, flops_per_token(CFG), peak)
print(f"practical peak: {peak / 1e12:.2f} TFLOPs per second   MFU: {share:.0%}")

# %% [markdown]
# **Expected output** (the last line depends on your machine)
#
# ```text
# hand example: 36%
# practical peak: 2.82 TFLOPs per second   MFU: 22%
# ```
#
# A tiny model on a CPU uses only part of the peak. Small matrices and Python overhead dominate. Most
# speed-ups below matter far more on a GPU, where the gap between naive and tuned code is large.

# %% [markdown]
# ## 4. Fused attention
#
# Chapter 03's attention builds the full grid of scores, of size tokens × tokens, for every head.
# It writes that grid to memory and reads it back several times. PyTorch's
# `scaled_dot_product_attention` does the same math in one fused kernel. On a GPU it uses
# FlashAttention, which never stores the grid at all. Our model switches with `fused_attention`.

# %%
torch.manual_seed(0)
naive = GPT(replace(CFG, fused_attention=False)).to(DEVICE)
fused = GPT(CFG).to(DEVICE)
fused.load_state_dict(naive.state_dict())
same = torch.allclose(naive(x)[0], fused(x)[0], atol=1e-4)
print(f"same outputs: {same}")
print(f"naive: {speed(naive):,.0f} tokens/s   fused: {speed(fused):,.0f} tokens/s")

# %% [markdown]
# **Expected output** (timings depend on your machine)
#
# ```text
# same outputs: True
# naive: 83,500 tokens/s   fused: 100,000 tokens/s
# ```
#
# With 128 tokens the grid is small, so the gain is modest. The grid grows with the square of the
# length: at 4,096 tokens it is 1,000 times bigger, and the fused kernel wins by far.

# %% [markdown]
# ## 5. Mixed precision: bf16
#
# Normal PyTorch numbers use 32 bits (fp32). **bf16** uses 16 bits: half the memory, and GPUs do
# its math several times faster. It keeps fp32's range but has fewer digits. That is fine for most
# of the network. **Autocast** picks bf16 for matrix multiplies and keeps fp32 where precision
# matters, such as sums in the loss.
#
# The older 16-bit format, fp16, has more digits but a tiny range. Small gradients round to zero,
# so it needs an extra **loss scaler**. bf16 does not, which is why modern training uses it.

# %% tags=["export=omni/train/precision.py"]
import contextlib
import functools

import torch

from omni.core.errors import ConfigError
from omni.train.loop import NoScaler

HALF = {"bf16": torch.bfloat16, "fp16": torch.float16}


def autocast_factory(dtype="fp32", device_type="cpu"):
    """Return a function with no arguments that opens the autocast context for `dtype`."""
    if dtype == "fp32":
        return contextlib.nullcontext
    if dtype in HALF:
        return functools.partial(torch.autocast, device_type=device_type, dtype=HALF[dtype])
    raise ConfigError(f"precision.dtype = {dtype!r} is not supported by the training loop: "
                      "use fp32, bf16, fp16 or auto. fp8 needs special kernels (bonus 02).")


def make_scaler(dtype, device_type="cpu"):
    """torch's GradScaler for fp16, whose small range turns tiny gradients into zeros; else none."""
    return torch.amp.GradScaler(device_type) if dtype == "fp16" else NoScaler()


def resolve_dtype(dtype, device):
    """precision.dtype "auto": bf16 where it is fast, fp16 on other CUDA GPUs, fp32 elsewhere."""
    if dtype != "auto":
        return dtype
    if fast_bf16(device):
        return "bf16"
    return "fp16" if torch.device(device).type == "cuda" else "fp32"


def fast_bf16(device):
    """True where bf16 math is fast: CUDA GPUs of compute capability 8.0 (Ampere) or newer."""
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8

# %% [markdown]
# Compare the two formats, then check that bf16 changes the loss only a little.

# %%
from omni.train.precision import autocast_factory, fast_bf16

for dtype in (torch.float32, torch.bfloat16, torch.float16):
    info = torch.finfo(dtype)
    print(f"{str(dtype):15s} largest {info.max:9.2e}   step near 1: {info.eps:.1e}")
torch.manual_seed(0)
model = GPT(CFG).to(DEVICE)
with autocast_factory("bf16", DEVICE)():
    low = model(x, y)[1].item()
print(f"loss fp32 {model(x, y)[1].item():.4f}   bf16 {low:.4f}")
print(f"bf16 is fast here: {fast_bf16(DEVICE)}")

# %% [markdown]
# **Expected output**
#
# ```text
# torch.float32   largest  3.40e+38   step near 1: 1.2e-07
# torch.bfloat16  largest  3.39e+38   step near 1: 7.8e-03
# torch.float16   largest  6.55e+04   step near 1: 9.8e-04
# loss fp32 6.9459   bf16 6.9459
# bf16 is fast here: False
# ```
#
# On many CPUs, bf16 is emulated and much slower than fp32. This laptop ran a bf16 step about 30
# times slower! Older GPUs do the same: the T4 on free Colab and Kaggle has no bf16 hardware. Be
# careful with `torch.cuda.is_bf16_supported()`: it says True there too, because bf16 works, only
# slowly. So `fast_bf16` asks for compute capability 8.0 (Ampere) or newer, and the benchmark below
# switches bf16 on only where it is fast. Always measure on the hardware you will train on.

# %% [markdown]
# ### fp16 and the loss scaler
#
# The T4 has fast fp16 math instead. fp16's problem is range: its smallest normal number is about
# 6e-5, so a gradient of 1e-8 becomes exactly zero, and that weight stops learning. The fix is a
# **loss scaler**: multiply the loss by a big factor (65,536 to start) before `backward`, so every
# gradient is that much larger. Then divide the gradients by the same factor before clipping and
# the update. If a gradient overflows to infinity, the scaler skips that update and halves the
# factor; after many good steps it doubles it again.

# %%
g = torch.tensor(1e-8)
print(f"gradient 1e-08 in fp16: {g.half().item():.1e}   "
      f"scaled by 65536 first: {(g * 65536).half().item() / 65536:.2e}")

# %% [markdown]
# **Expected output**
#
# ```text
# gradient 1e-08 in fp16: 0.0e+00   scaled by 65536 first: 1.00e-08
# ```
#
# Chapter 05's loop has a `scaler` hook for this. `precision.dtype = "fp16"` turns on fp16
# autocast and torch's `GradScaler`. `precision.dtype = "auto"` picks for you: bf16 where it is
# fast, fp16 on older GPUs such as the T4, and fp32 on a CPU. On a free T4, pass
# `precision.dtype=auto` to `omni train`. Measured on a T4 with the full-size models of Chapters
# 05 and 06: 3.5 and 2.9 times faster than fp32, using about 20% less memory. Quality held too.
# The smoke runs of both chapters reached the same validation loss in fp16 as in fp32: within
# -0.012 to +0.030 over two seeds, less than the 0.04 to 0.11 gap between the seeds themselves.
# The scaler never had to skip an update.

# %% [markdown]
# ## 6. torch.compile
#
# Normally PyTorch runs one operation at a time, and each one reads and writes memory. The
# `torch.compile` function traces the model once, then *fuses* chains of small operations into
# bigger kernels. The first step is slow, because compiling takes time. Later steps are faster. Call
# `model.compile()` so the parameter names stay the same and checkpoints still load.

# %%
torch.manual_seed(0)
model = GPT(CFG).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
eager = speed(model, opt)
if CAN_COMPILE:
    model.compile()
    start = time.perf_counter()
    make_step(model, opt)()
    print(f"first compiled step: {time.perf_counter() - start:.1f} s")
    print(f"eager: {eager:,.0f} tokens/s   compiled: {speed(model, opt):,.0f} tokens/s")
else:
    print("torch.compile is not supported here; skipping")

# %% [markdown]
# **Expected output** (timings depend on your machine)
#
# ```text
# first compiled step: 5.5 s
# eager: 87,000 tokens/s   compiled: 84,000 tokens/s
# ```
#
# On a laptop CPU, compiling a tiny model barely helps: the matrix multiplies were already the
# cost. On a GPU, the same switch often gives 1.3 to 2 times the speed. That is why we measure
# instead of assuming.

# %% [markdown]
# ## 7. Trading compute for memory
#
# Two tricks let a bigger model or batch fit in memory:
#
# - **gradient checkpointing:** do not keep each block's intermediate values for the backward
#   pass. Recompute them when needed. This saves memory and costs about one extra forward pass.
# - **gradient accumulation:** run several small batches, add up their gradients, then take one
#   optimizer step. The result is the same as one big batch.
#
# Chapter 06's model has a `gradient_checkpointing` switch. Check that both tricks give the same
# gradients as plain training.

# %%
from omni.nn.modern.model import ModernConfig, ModernGPT


def grads(model, batches):
    """Gradients after backward on the mean loss over `batches` (a list of (x, y) pairs)."""
    model.zero_grad()
    for bx, by in batches:
        (model(bx, by)[1] / len(batches)).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


torch.manual_seed(0)
modern = ModernGPT(ModernConfig(vocab_size=CFG.vocab_size, seq_len=128, d_model=128, n_layers=4,
                                n_heads=4, n_kv_heads=2)).to(DEVICE)
plain = grads(modern, [(x, y)])
modern.gradient_checkpointing = True
print(f"checkpointing, same gradients: {torch.allclose(plain, grads(modern, [(x, y)]))}")
modern.gradient_checkpointing = False
micro = list(zip(x.split(4), y.split(4), strict=True))
print(f"4 x 4 accumulated = 1 x 16: {torch.allclose(plain, grads(modern, micro), atol=1e-6)}")

# %% [markdown]
# **Expected output**
#
# ```text
# checkpointing, same gradients: True
# 4 x 4 accumulated = 1 x 16: True
# ```
#
# Set `train.grad_checkpointing = true` or `train.grad_accum = 4` in a config to use them.

# %% [markdown]
# ## 8. A fused optimizer
#
# AdamW updates every parameter with a few small operations. By default PyTorch groups them per
# operation over all tensors. The fused version does the whole update in one kernel. Set
# `optim.fused = true`. The numbers are the same; only the speed changes.

# %%
torch.manual_seed(0)
params = [torch.randn(256, 256, requires_grad=True) for _ in range(40)]
for p in params:
    p.grad = torch.randn_like(p)
for name, kwargs in [("one by one", {"foreach": False}), ("grouped", {"foreach": True}),
                     ("fused", {"fused": True})]:
    opt = torch.optim.AdamW(params, lr=1e-3, **kwargs)
    print(f"{name:10s} {time_steps(opt.step, 3 if SMOKE else 20) * 1e3:6.2f} ms per update")

# %% [markdown]
# **Expected output** (timings depend on your machine)
#
# ```text
# one by one   9.47 ms per update
# grouped      8.88 ms per update
# fused        1.39 ms per update
# ```

# %% [markdown]
# ## 9. Muon: a better optimizer for matrices
#
# AdamW scales each number of a gradient on its own. **Muon** treats a weight matrix as a whole. It
# takes the momentum of the gradient and makes it **orthogonal**: every direction gets an equal
# push, so rare but useful directions are not drowned out. In recent speed records, Muon reaches the
# same loss in fewer steps than AdamW.
#
# Making a matrix orthogonal means setting all its **singular values** to 1. A singular value
# measures how much the matrix stretches one direction. Exact methods are slow. Muon uses five
# rounds of a cheap polynomial, the **Newton–Schulz iteration**. It does not reach exactly 1; it
# lands every value between about 0.7 and 1.1, which works as well.

# %% tags=["export=omni/train/optim/muon.py"]
import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)  # tuned so five rounds pull values into about 0.7 to 1.1


def newton_schulz(g, steps=5, eps=1e-7):
    """Push every singular value of matrix g toward 1 (bf16 on a GPU, fp32 elsewhere)."""
    a, b, c = NS_COEFFS
    x = g.to(torch.bfloat16 if g.is_cuda else torch.float32)
    x = x / (x.norm() + eps)  # now every singular value is at most 1
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T  # work with the smaller of the two square products
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T if tall else x

# %% [markdown]
# Muon is only for the hidden weight matrices. Embeddings, the output head, norms and biases still
# use AdamW. So one optimizer holds both kinds of group. Each group's step size is `lr × lr_scale`,
# so Chapter 05's loop can keep setting `lr` for its schedule.

# %% tags=["export=omni/train/optim/muon.py"]
class MuonAdamW(torch.optim.Optimizer):
    """Muon for groups with use_muon=True and AdamW for the rest, in one optimizer."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                 momentum=0.95, ns_steps=5):
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                        momentum=momentum, ns_steps=ns_steps, use_muon=False, lr_scale=1.0)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Update every parameter that has a gradient."""
        for group in self.param_groups:
            lr = group["lr"] * group["lr_scale"]
            update = self._muon if group["use_muon"] else self._adamw
            for p in group["params"]:
                if p.grad is not None:
                    update(p, self.state[p], group, lr)

    def _muon(self, p, state, group, lr):
        """Momentum, then orthogonalize, then a step scaled for the matrix shape."""
        buf = state.setdefault("momentum", torch.zeros_like(p))
        buf.mul_(group["momentum"]).add_(p.grad)
        g = p.grad.add(buf, alpha=group["momentum"])  # Nesterov: look one step ahead
        update = newton_schulz(g, group["ns_steps"]).to(p.dtype)
        scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
        p.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr * scale)

    def _adamw(self, p, state, group, lr):
        """The standard AdamW update, with bias correction."""
        if not state:
            state.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
        state["step"] += 1
        b1, b2 = group["betas"]
        state["exp_avg"].lerp_(p.grad, 1 - b1)
        state["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
        m_hat = state["exp_avg"] / (1 - b1 ** state["step"])
        v_hat = state["exp_avg_sq"] / (1 - b2 ** state["step"])
        p.mul_(1 - lr * group["weight_decay"])
        p.addcdiv_(m_hat, v_hat.sqrt().add_(group["eps"]), value=-lr)

# %% [markdown]
# Now the rule for which parameter goes where. It becomes `omni/train/optim/build.py`, which also
# builds the optimizer that `optim.name` asks for.

# %% tags=["export=omni/train/optim/build.py"]
import torch

from omni.train.optim.muon import MuonAdamW


def split_params(model):
    """Return (muon, adamw) lists: hidden 2-D matrices go to Muon, everything else to AdamW."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            hidden_matrix = p.dim() == 2 and not any(k in name for k in ("emb", "head"))
            (muon if hidden_matrix else adamw).append(p)
    return muon, adamw


def build_optimizer(model, cfg):
    """The optimizer that optim.name asks for: adamw, muon+adamw or sgd."""
    o = cfg.optim
    if o.name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o.lr, momentum=0.9)
    muon, adamw = split_params(model) if o.name == "muon+adamw" else ([], list(model.parameters()))
    groups = [{"params": [p for p in adamw if p.dim() >= 2], "weight_decay": o.weight_decay},
              {"params": [p for p in adamw if p.dim() < 2], "weight_decay": 0.0}]
    if o.name == "adamw":
        return torch.optim.AdamW([g for g in groups if g["params"]], lr=o.lr,
                                 betas=tuple(o.betas), fused=o.fused or None)
    groups.append({"params": muon, "use_muon": True, "lr_scale": o.muon_lr / o.lr,
                   "weight_decay": o.weight_decay})
    return MuonAdamW([g for g in groups if g["params"]], lr=o.lr, betas=o.betas)

# %% [markdown]
# Check the singular values before and after, and see which parameters Muon gets.

# %%
from omni.train.optim.build import split_params
from omni.train.optim.muon import newton_schulz

torch.manual_seed(0)
g = torch.randn(128, 32)
before, after = torch.linalg.svdvals(g), torch.linalg.svdvals(newton_schulz(g))
print(f"before: {before.min():.1f} to {before.max():.1f}   after: {after.min():.2f} to "
      f"{after.max():.2f}")
muon, adamw = split_params(GPT(CFG).to(DEVICE))
print(f"Muon gets {len(muon)} matrices; AdamW gets {len(adamw)} tensors")

# %% [markdown]
# **Expected output**
#
# ```text
# before: 6.3 to 16.1   after: 0.68 to 1.04
# Muon gets 16 matrices; AdamW gets 36 tensors
# ```
#
# Each of the 4 blocks gives Muon 4 matrices: attention in and out, feed-forward in and out. The
# embedding table (shared with the head), the norms and the biases stay with AdamW.

# %% [markdown]
# ## 10. Plug it all into Chapter 05's loop
#
# Chapter 05's loop has **hooks**: places where later chapters plug in behavior without editing
# it. This function builds them from the config. Every training stage from Chapter 11 on calls it.
# It becomes `omni/train/hooks.py`.

# %% tags=["export=omni/train/hooks.py"]
import torch

from omni.core.device import DEVICE, capabilities
from omni.train.loop import TrainHooks
from omni.train.optim.build import build_optimizer
from omni.train.precision import autocast_factory, make_scaler, resolve_dtype


def hooks_from_config(cfg, device=DEVICE):
    """TrainHooks for Chapter 05's loop, built from precision.*, optim.* and train.*."""
    device = torch.device(device)

    def wrap_model(model):
        """Switch on gradient checkpointing when asked and the model supports it."""
        if cfg.train.grad_checkpointing and hasattr(model, "gradient_checkpointing"):
            model.gradient_checkpointing = True
        return model

    def compile_model(model):
        """Compile in place, so parameter names stay the same, when asked and supported."""
        if cfg.precision.compile and capabilities(device).compile_supported:
            model.compile()
        return model

    dtype = resolve_dtype(cfg.precision.dtype, device)  # "auto" -> bf16, fp16 or fp32 here
    return TrainHooks(wrap_model=wrap_model, build_optimizer=build_optimizer,
                      autocast=autocast_factory(dtype, device.type),
                      scaler=make_scaler(dtype, device.type), compile_model=compile_model)

# %% [markdown]
# Train the same model twice with Chapter 05's `train`: once with AdamW, once with Muon. Only the
# config changes.

# %%
from omni.core.config import load_config
from omni.train.hooks import hooks_from_config
from omni.train.loop import train

for name in ("adamw", "muon+adamw"):
    cfg = load_config("configs/smoke.toml", [f"optim.name={name}", "train.max_steps=150",
                                             "eval.every_steps=150", "eval.iters=10"])
    if SMOKE:
        cfg.train.max_steps = cfg.eval.every_steps = 20
    cfg.model.vocab_size = tok.vocab_size
    torch.manual_seed(0)
    result = train(GPT(GPTConfig.from_config(cfg)), data, cfg, hooks_from_config(cfg))
    print(f"{name:11s} validation loss after {cfg.train.max_steps} steps: {result['val_loss']:.3f}")

# %% [markdown]
# **Expected output**
#
# ```text
# adamw       validation loss after 150 steps: 6.260
# muon+adamw  validation loss after 150 steps: 4.894
# ```
#
# Same steps, same data, lower loss. A lower loss at equal steps means fewer steps for a target
# loss, which is a speed-up of its own.

# %% [markdown]
# ## 11. Keep the model busy: prefetch data
#
# If preparing a batch takes time, the model waits. A **prefetcher** prepares the next batches in a
# background thread while the current step runs. Here a fake slow loader takes 10 milliseconds per
# batch. This becomes `omni/data/prefetch.py`.

# %% tags=["export=omni/data/prefetch.py"]
import queue
import threading

from omni.core.device import DEVICE


class Prefetcher:
    """Wrap a data source: a background thread prepares the next batches while the model trains."""

    def __init__(self, data, depth=2):
        self.data, self.depth, self.queues = data, depth, {}
        self.meta = getattr(data, "meta", None)

    def get_batch(self, split, batch_size, seq_len, device=DEVICE):
        """Same as data.get_batch, but the batch is usually ready already."""
        key = (split, batch_size, seq_len, str(device))
        if key not in self.queues:
            self.queues[key] = queue.Queue(maxsize=self.depth)
            threading.Thread(target=self._fill, args=key, daemon=True).start()
        return self.queues[key].get()

    def _fill(self, split, batch_size, seq_len, device):
        """Keep one queue full; the thread ends when the program ends."""
        q = self.queues[(split, batch_size, seq_len, device)]
        while True:
            q.put(self.data.get_batch(split, batch_size, seq_len, device))

# %% [markdown]
# Time a training step with the slow loader, then with the prefetcher in front of it.

# %%
from omni.data.prefetch import Prefetcher


class SlowData:
    """A data source that takes 10 ms per batch, like a busy disk or heavy decoding."""

    def get_batch(self, *args):
        """Wait, then return a batch from the real data."""
        time.sleep(0.01)
        return data.get_batch(*args)


def loader_step(source, model, opt):
    """Return a step function that fetches its own batch from `source`."""
    def step():
        """Fetch a batch, then train on it."""
        bx, by = source.get_batch("train", 16, 128)
        model(bx, by)[1].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return step


torch.manual_seed(0)
model = GPT(CFG).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for name, source in [("slow loader", SlowData()), ("prefetched", Prefetcher(SlowData()))]:
    ms = time_steps(loader_step(source, model, opt), 5 if SMOKE else 30) * 1e3
    print(f"{name:12s} {ms:5.1f} ms per step")

# %% [markdown]
# **Expected output** (timings depend on your machine)
#
# ```text
# slow loader   33.3 ms per step
# prefetched    21.9 ms per step
# ```
#
# The 10 milliseconds of waiting disappear behind the computation. A thread works here because
# waiting releases Python's lock. Heavy Python work, such as tokenizing on the fly, needs separate
# processes instead, such as PyTorch's `DataLoader` with `num_workers`.

# %% [markdown]
# ## 12. The benchmark ladder
#
# Now put it together. The *ladder* switches the speed-ups on one after another, each on top of
# the ones before. For every rung it trains a fresh model for the same number of steps and reports
# speed and validation loss. A rung is skipped, with the reason, where the device cannot benefit.
# This is the rest of `omni/bench/harness.py`.

# %% tags=["export=omni/bench/harness.py"]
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

# %% [markdown]
# Two more functions: one trains and times a single config, the other climbs the ladder.

# %% tags=["export=omni/bench/harness.py"]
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

# %% [markdown]
# The ladder itself, and a table printer. On a GPU the ladder takes half an hour or more. Give it a
# `results` file, and it saves each finished rung at once; run it again after a stop, and it skips
# the rungs it already measured with the same settings.

# %% tags=["export=omni/bench/harness.py"]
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

# %% [markdown]
# Climb the ladder on this machine with the smoke config, using 60 steps per rung.

# %%
from omni.bench.harness import format_table, run_ladder

steps = 8 if SMOKE else 60
overrides = [f"train.max_steps={steps}", "run.out_dir=../../runs"]
print(format_table(run_ladder("configs/smoke.toml", overrides, data=data)))

# %% [markdown]
# **Expected output** (on a laptop CPU; timings depend on your machine)
#
# ```text
# | Rung | Tokens/s | Speed-up | Val loss | Peak memory |
# |---|---|---|---|---|
# | baseline (Chapter 05) | 78,953 | 1.00x | 6.262 | n/a |
# | + fused attention | 95,446 | 1.21x | 6.268 | n/a |
# | + bf16 autocast | skipped: bf16 is slow on this device | | | |
# | + fused AdamW | 104,292 | 1.32x | 6.271 | n/a |
# | + torch.compile | 91,080 | 1.15x | 6.265 | n/a |
# | + Muon | 60,767 | 0.77x | 5.439 | n/a |
# ```
#
# Read the last row carefully. Muon is slower per step on a CPU: its extra matrix multiplies are
# large next to this tiny model. But it reaches a far lower loss in the same steps. Fewer steps for
# the same loss can still win on time; exercise 3 explores this. On a CPU, the other gains are
# small. On a 24 GB GPU, the same ladder with a bigger model is expected to
# reach at least 3 times the baseline speed at equal or better loss. The reference GPU table is
# saved in `expected/` once it is measured.

# %% [markdown]
# ## 13. The whole chapter in one command
#
# The function below runs the ladder from a config and prints the table. If it stops, run the same
# command again to continue; add `--fresh` to start over. It goes into `summary.py`. The command
# `omni bench all --config ...` does the same, on a GPU if there is one.

# %% tags=["summary"]
def main(argv=None):
    """Run the efficiency ladder for a config and print the results table."""
    import argparse
    from pathlib import Path

    from omni.bench.harness import format_table, run_ladder
    from omni.core.config import load_config
    from omni.core.device import DEVICE

    parser = argparse.ArgumentParser(description="Chapter 08: efficiency on one GPU")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("--fresh", action="store_true", help="ignore rungs saved by earlier runs")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    results = Path(cfg.run.out_dir) / (cfg.run.name or "bench") / "ladder.jsonl"
    if args.fresh:
        results.unlink(missing_ok=True)
    rows = run_ladder(args.config, args.overrides, device=args.device, results=results)
    print(format_table(rows))

# %% [markdown]
# Run it here with the smoke config: 5 steps per rung, so it only checks that everything works.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs"])

# %% [markdown]
# **Expected output** (5 steps cannot measure speed well; the full config can)
#
# ```text
# | Rung | Tokens/s | Speed-up | Val loss | Peak memory |
# |---|---|---|---|---|
# | baseline (Chapter 05) | ... | 1.00x | ... | n/a |
# | + fused attention | ... | ... | ... | n/a |
# | + bf16 autocast | skipped: bf16 is slow on this device | | | |
# | + fused AdamW | ... | ... | ... | n/a |
# | + torch.compile | ... | ... | ... | n/a |
# | + Muon | ... | ... | ... | n/a |
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | A speed-up looks huge, then vanishes | Timed without warm-up or without waiting for the GPU | Skip warm-up steps; synchronize before reading the clock |
# | Loss gets worse after a "speed-up" | Precision too low, or a learning rate tuned for another optimizer | Compare validation loss at equal steps; retune the learning rate |
# | bf16 makes training slower | The device emulates bf16 | Use bf16 only on GPUs that support it |
# | The first step takes a minute | `torch.compile` is compiling | Expected; exclude it from timings |
# | The GPU sits idle between steps | The data loader is too slow | Prefetch, or use worker processes |
# | Out of memory | Batch, model or activations too big | Accumulate gradients; turn on checkpointing; use bf16 |

# %% [markdown]
# ## Scale-up path
#
# - **On one GPU:** run `omni bench all --config configs/full.toml --device cuda`. Larger models
#   and longer sequences show bigger gains from every rung.
# - **On newer GPUs:** fp8 numbers double the speed of matrix multiplies again (bonus 02).
# - **On many GPUs:** Chapter 10 adds data and model parallelism through the same hooks.

# %% [markdown]
# ## Recap
#
# - Measure with warm-up and synchronization, and profile before you optimize.
# - Model FLOPs utilization tells you how much of the hardware's peak you use.
# - Fused attention, bf16, a fused optimizer and compilation each remove wasted memory traffic.
# - Muon orthogonalizes updates for weight matrices and reaches a lower loss in the same steps.
# - Every speed-up is a config switch, and a speed-up counts only if the loss holds.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** measure how speed changes with the batch size.
# 2. **Core:** find a slow data loader, and fix it.
# 3. **Stretch:** tune Muon's learning rate.
#
# ## Further reading
#
# - [Pretraining frameworks](../../docs/resources.md#4-pretraining-frameworks-scale-up): how
#   large codebases combine these speed-ups.
# - [Minimal codebases](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line):
#   modded-nanogpt and nanochat, where Muon set speed records.
# - [Courses, books and playbooks](../../docs/resources.md#1-courses-books-playbooks): the Ultra-Scale
#   Playbook explains memory and speed in depth.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
