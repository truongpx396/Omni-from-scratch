# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Chapter 09: Scaling laws and experiment design
#
# **In one sentence:** you will train a few tiny models, fit a curve through their results, and
# predict the loss of a model ten times bigger before you train it.
#
# **Everyday analogy:** a weather forecaster does not wait for tomorrow. They fit a pattern to
# past days and predict. Here the past days are small, cheap training runs.

# %% [markdown]
# ## What you will build
#
# ```mermaid
# flowchart LR
#     A[Five tiny runs] --> B[Loss against compute]
#     B --> C[Fit a power law]
#     C --> D[Predict a 10x run]
#     D --> E[Train it and check]
#     C --> F[Compute planner]
#     classDef run fill:#dbe9ff,stroke:#1565c0
#     classDef fit fill:#fff3bf,stroke:#f9a825
#     classDef out fill:#ecdcff,stroke:#6a1b9a
#     class A,E run
#     class B,C fit
#     class D,F out
# ```
#
# Big training runs cost a lot, so labs plan them with small ones. The loss of a well-run model
# falls along a smooth curve as compute grows. Measure the curve on cheap runs, and you can read
# off the loss of an expensive one. You will also build a planner that turns a budget into a model
# size, a token count, a time and a cost.

# %% [markdown]
# ## At a glance
#
# | | |
# |---|---|
# | **You will** | design a sweep, fit a scaling law, predict a 10x run within 5%, plan a run from a budget, and design fair small experiments |
# | **You need** | Chapter 06 (the modern model) and Chapter 08 (the benchmark tools) |
# | **Reading time** | about 75 minutes |
# | **Compute** | about 6 minutes on a laptop CPU. Full sweep: about 2 hours on one 24 GB GPU. |
# | **Tracks** | required for every track |

# %% [markdown]
# ## Setup
#
# We load the sweep config and tokenize the whole 5 MB sample once. Every run in this chapter
# shares those token shards, so only the model changes.

# %%
import os

import numpy as np

from omni.bench.harness import prepare_data
from omni.core.config import load_config

SMOKE = bool(os.environ.get("OMNI_SMOKE"))  # the chapter's tests set this to keep runs short
CONFIG = "configs/smoke.toml" if SMOKE else "configs/sweep.toml"
cfg = load_config(CONFIG, ["run.out_dir=../../runs"])
data = prepare_data(cfg)
print(f"{data.meta['train_tokens']:,} training tokens, vocabulary {data.meta['vocab_size']}")

# %% [markdown]
# **Expected output**
#
# ```text
# 1,890,174 training tokens, vocabulary 1024
# ```

# %% [markdown]
# ## 1. The shape of a scaling law
#
# Train bigger models on more data, and the loss falls. It falls fast at first, then slower. The
# pattern that fits best is a **power law** with a floor:
#
# loss = E + A × C^(−α)
#
# Here C is the training compute, E is the loss no model can beat (the text is partly random), and
# A and α set how fast the rest shrinks. Training compute is about 6 × N × D floating-point
# operations (FLOPs), for N parameters and D tokens.
#
# **By hand:** take E = 2, A = 100 and α = 0.2. At C = 10¹⁰, C^(−0.2) = 10⁻², so loss = 2 + 1 =
# 3. Ten times more compute multiplies that 1 by 10^(−0.2) ≈ 0.63, so the loss becomes 2.63.
# Every 10x of compute removes the same share of what is left above the floor.

# %% [markdown]
# ## 2. Fitting the curve
#
# Without the floor, a power law is a straight line on a log-log plot: log(loss) = log(A) − α ×
# log(C). With the floor, we try many values of E. For each, we fit the straight line to
# log(loss − E), and keep the E whose curve is closest to the data. A finer search around the best
# E sharpens it. This becomes `omni/scaling/laws.py`.

# %% tags=["export=omni/scaling/laws.py"]
import numpy as np


def predict(fit, compute):
    """Loss that a fit {E, A, alpha} predicts at the given training compute."""
    return fit["E"] + fit["A"] * np.asarray(compute, dtype=float) ** -fit["alpha"]


def fit_with_floor(compute, loss, floor):
    """Best {E, A, alpha} for a fixed floor E: a straight-line fit of log(loss - E) on log(C)."""
    slope, intercept = np.polyfit(np.log(compute), np.log(loss - floor), 1)
    return {"E": float(floor), "A": float(np.exp(intercept)), "alpha": float(-slope)}


def fit_power_law(compute, loss, grid=200, rounds=4):
    """Fit loss = E + A * compute^(-alpha); return the dict {E, A, alpha}."""
    compute, loss = np.asarray(compute, dtype=float), np.asarray(loss, dtype=float)
    lo, hi, best = 0.0, loss.min() * (1 - 1e-6), None
    for _ in range(rounds):  # a coarse search over E, then finer searches around the best one
        floors = np.linspace(lo, hi, grid)
        fits = [fit_with_floor(compute, loss, e) for e in floors]
        errors = [((predict(f, compute) - loss) ** 2).sum() for f in fits]
        best = fits[int(np.argmin(errors))]
        step = (hi - lo) / (grid - 1)
        lo, hi = max(0.0, best["E"] - step), min(loss.min() * (1 - 1e-9), best["E"] + step)
    return best

# %% [markdown]
# Two more helpers: the compute you need for a target loss, and the compute-optimal split between
# model size and data, which section 6 explains.

# %% tags=["export=omni/scaling/laws.py"]
def compute_for_loss(fit, target):
    """Training compute at which the fit reaches `target` loss (which must be above E)."""
    return ((target - fit["E"]) / fit["A"]) ** (-1 / fit["alpha"])


def chinchilla_optimal(compute, tokens_per_param=20.0):
    """(parameters, tokens) that spend `compute` = 6 N D best, with D = tokens_per_param × N."""
    params = (compute / (6 * tokens_per_param)) ** 0.5
    return params, tokens_per_param * params

# %% [markdown]
# Check the hand example. Then hide a known law in made-up points, and see if the fit finds it.

# %%
from omni.scaling.laws import fit_power_law, predict

print("hand example:", predict({"E": 2.0, "A": 100.0, "alpha": 0.2}, [1e10, 1e11]).round(2))
fake_c = np.logspace(10, 13, 6)
fake_loss = predict({"E": 1.8, "A": 40.0, "alpha": 0.08}, fake_c)
print("recovered:", {k: round(v, 3) for k, v in fit_power_law(fake_c, fake_loss).items()})

# %% [markdown]
# **Expected output**
#
# ```text
# hand example: [3.   2.63]
# recovered: {'E': 1.8, 'A': 40.0, 'alpha': 0.08}
# ```

# %% [markdown]
# ## 3. Designing a sweep
#
# A sweep is a series of runs where one thing grows and everything else stays fixed. Our rules:
#
# - **one knob:** only the width (d_model) changes. Depth, data, learning rate and seed stay the
#   same, and every attention head keeps the same size.
# - **data grows with the model:** each run trains on a fixed number of tokens per parameter.
# - **count the right parameters:** the token table is a lookup, not compute. Scaling laws use the
#   **non-embedding parameters**.
# - **spread the sizes:** space them so the compute grows by a similar factor each time.
#
# Planning a point needs no training: build the model, count its parameters, and work out the
# steps and compute. This becomes `omni/scaling/sweep.py`.

# %% tags=["export=omni/scaling/sweep.py"]
import copy
import json
import time
from pathlib import Path

import torch

from omni.bench.harness import build_model
from omni.core.checkpoint import find_checkpoint
from omni.core.config import config_sha
from omni.core.device import DEVICE
from omni.core.seed import seed_everything
from omni.train.loop import batch_size, evaluate, train


def non_embedding_params(model):
    """Parameters outside the embedding tables: the size that scaling laws use."""
    tables = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    return sum(p.numel() for p in model.parameters() if id(p) not in tables)


def plan_point(cfg, data, d_model, tokens=None):
    """Config, model and row (params, tokens, steps, compute) for one width, before training."""
    c = copy.deepcopy(cfg)
    c.model.d_model, c.model.n_kv_heads = d_model, None
    c.model.n_heads = max(1, d_model // cfg.sweep.head_dim)
    c.model.vocab_size = data.meta["vocab_size"]
    seed_everything(c.run.seed)
    model = build_model(c)
    params = non_embedding_params(model)
    per_step = batch_size(c) * c.data.seq_len * c.train.grad_accum
    steps = max(20, round((tokens or c.sweep.tokens_per_param * params) / per_step))
    c.train.max_steps = c.eval.every_steps = steps
    row = {"d_model": d_model, "params": params, "tokens": steps * per_step, "steps": steps,
           "compute": 6 * params * steps * per_step}
    return c, model, row

# %% [markdown]
# Running a point trains the planned model and adds its validation loss to the row. On a GPU, a
# sweep can take hours, and it may stop halfway. Two habits make it safe to run again:
#
# - each point gets its own folder with checkpoints, so a stopped point continues where it was;
# - each finished row is written at once, tagged with a fingerprint of its exact settings. A rerun
#   skips the rows it already has, and redoes any whose settings changed.
#
# Here is one point.

# %% tags=["export=omni/scaling/sweep.py"]
def run_point(cfg, data, d_model, device=DEVICE, run_dir=None):
    """Train one sweep model, continuing from run_dir's checkpoint; return its row with val_loss."""
    c, model, row = plan_point(cfg, data, d_model)
    resume = find_checkpoint(Path(run_dir) / "checkpoints" / "last") if run_dir else None
    start = time.perf_counter()
    result = train(model, data, c, run_dir=run_dir and Path(run_dir), resume=resume, device=device)
    loss = result["val_loss"]
    if loss is None:  # the checkpoint was already at the last step
        loss = evaluate(model, data, c, device=device)
    return {**row, "val_loss": loss, "seconds": round(time.perf_counter() - start, 1),
            "settings": config_sha(c)}

# %% [markdown]
# The sweep runs every width. It starts by reading the rows that earlier runs saved, and keeps
# those whose fingerprint still matches.

# %% tags=["export=omni/scaling/sweep.py"]
def run_sweep(cfg, data, out_file=None, device=DEVICE, fresh=False):
    """Run every width in sweep.widths, skipping rows already in out_file; print and return rows."""
    out_file = Path(out_file) if out_file else None
    plans = {d: config_sha(plan_point(cfg, data, d)[0]) for d in cfg.sweep.widths}
    done = {} if fresh or not out_file or not out_file.exists() else {
        r.get("settings"): r for r in load_rows([out_file])}
    rows = [done[plans[d]] for d in cfg.sweep.widths if plans[d] in done]
    if out_file:  # keep only rows that match today's settings
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for d_model in cfg.sweep.widths:
        if plans[d_model] in done:
            print(format_row(done[plans[d_model]]), "(saved earlier)")
            continue
        point_dir = out_file.parent / f"d{d_model}" if out_file else None
        rows.append(run_point(cfg, data, d_model, device, point_dir))
        print(format_row(rows[-1]))
        if out_file:
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")
    return sorted(rows, key=lambda r: r["compute"])


def format_row(row):
    """One readable line for a sweep row."""
    return (f"d_model {row['d_model']:4d}   {row['params'] / 1e3:7.0f}k params   "
            f"{row['tokens'] / 1e6:5.2f}M tokens   compute {row['compute']:.2e}   "
            f"val loss {row['val_loss']:.3f}")

# %% [markdown]
# Two last helpers: read rows back from sweep files, and find the width whose planned compute is
# closest to a target.

# %% tags=["export=omni/scaling/sweep.py"]
def load_rows(paths):
    """All rows from one or more sweep.jsonl files, sorted by compute."""
    rows = [json.loads(line) for p in paths for line in Path(p).read_text("utf-8").splitlines()
            if line.strip()]
    return sorted(rows, key=lambda r: r["compute"])


def width_for_compute(cfg, data, compute):
    """The width (a multiple of sweep.head_dim) whose planned compute is closest to `compute`."""
    step, d_model, best = cfg.sweep.head_dim, cfg.sweep.head_dim, None
    while True:
        planned = plan_point(cfg, data, d_model)[2]["compute"]
        if best is None or abs(planned - compute) < abs(best[1] - compute):
            best = (d_model, planned)
        if planned > compute:
            return best[0]
        d_model += step

# %% [markdown]
# ## 4. Run the sweep
#
# Five widths, from 32 to 128. Each model trains on 5 tokens per parameter. The biggest run uses
# about 330 times the compute of the smallest.

# %%
from omni.scaling.sweep import run_sweep

rows = run_sweep(cfg, data, out_file=f"../../runs/{cfg.run.name}/sweep.jsonl")

# %% [markdown]
# **Expected output** (losses vary by about ±0.1 between machines and seeds)
#
# ```text
# d_model   32        21k params    0.10M tokens   compute 1.28e+10   val loss 6.027
# d_model   48        56k params    0.28M tokens   compute 9.25e+10   val loss 5.424
# d_model   64       107k params    0.53M tokens   compute 3.43e+11   val loss 4.991
# d_model   96       222k params    1.11M tokens   compute 1.47e+12   val loss 4.535
# d_model  128       377k params    1.89M tokens   compute 4.27e+12   val loss 4.040
# ```

# %% [markdown]
# ## 5. Predict a 10x run, then check
#
# Fit the law to the five points. Then plan a run with 10 times the compute of the biggest one,
# and write down the predicted loss *before* training it. Only then train it.

# %%
from omni.scaling.sweep import plan_point, run_point, width_for_compute

fit = fit_power_law([r["compute"] for r in rows], [r["val_loss"] for r in rows])
print("fit:", {k: round(v, 3) for k, v in fit.items()})
target = cfg.sweep.predict_factor * rows[-1]["compute"]
width = width_for_compute(cfg, data, target)
planned = plan_point(cfg, data, width)[2]
guess = float(predict(fit, planned["compute"]))
print(f"plan: d_model {width}, compute {planned['compute']:.2e}, predicted loss {guess:.3f}")
measured = run_point(cfg, data, width, run_dir=f"../../runs/{cfg.run.name}/check")["val_loss"]
print(f"measured loss {measured:.3f}   error {abs(guess - measured) / measured:.1%}")

# %% [markdown]
# **Expected output** (takes about 4 minutes)
#
# ```text
# fit: {'E': 0.0, 'A': 29.254, 'alpha': 0.067}
# plan: d_model 224, compute 4.15e+13, predicted loss 3.561
# measured loss 3.570   error 0.2%
# ```
#
# The prediction is within 0.2%, from runs that together cost less than a sixth of the checked
# run. Part of that is luck: seed noise alone is about 2% here (section 8). Expect errors of a few
# percent; the target is 5%. The floor E came out at zero: five tiny runs cannot locate it. That is fine for a
# prediction close by, but do not read E as the true limit of the data.

# %% [markdown]
# ## 6. Spending compute well
#
# For a fixed budget C = 6 N D, you can train a big model on few tokens or a small model on many.
# The Chinchilla study fitted laws like ours over hundreds of runs. Its answer: grow both together,
# with about *20 tokens per parameter*. Our sweep used 5, because the sample holds only about 2
# million tokens. Fewer tokens per parameter is still a fair sweep, as long as every point uses
# the same ratio.
#
# Many released models train far longer than 20 tokens per parameter. A smaller model costs less
# to serve, so the extra training pays off later.
#
# **By hand:** take C = 6 × 10²⁰ FLOPs and 20 tokens per parameter. Then N = √(C / 120) = √(5 ×
# 10¹⁸) ≈ 2.2 × 10⁹ parameters, and D = 20 × N ≈ 45 billion tokens.

# %%
from omni.scaling.laws import chinchilla_optimal

params, tokens = chinchilla_optimal(6e20)
print(f"{params / 1e9:.2f}B parameters, {tokens / 1e9:.0f}B tokens")

# %% [markdown]
# **Expected output**
#
# ```text
# 2.24B parameters, 45B tokens
# ```

# %% [markdown]
# ## 7. A compute planner
#
# Now turn a budget into a plan. Hours on a GPU give compute: peak speed × the share we really use
# (from Chapter 08) × seconds. Chinchilla's rule splits it into parameters and tokens. A rule of
# thumb picks a shape: about 12 × layers × d_model² parameters, with d_model about 64 × layers.
# This becomes `omni/scaling/planner.py`, which the command `omni plan` uses.

# %% tags=["export=omni/scaling/planner.py"]
from omni.core.errors import ConfigError
from omni.core.estimate import HARDWARE
from omni.scaling.laws import chinchilla_optimal


def shape_for_params(params, aspect=64, multiple=64):
    """(layers, width) for about `params` non-embedding parameters, with width ≈ aspect × layers."""
    layers = max(1, round((params / (12 * aspect**2)) ** (1 / 3)))
    d_model = max(multiple, round((params / (12 * layers)) ** 0.5 / multiple) * multiple)
    return layers, d_model


def plan(hardware="rtx4090-24gb", hours=None, usd=None, tokens_per_param=20.0, mfu=None):
    """Turn a budget (hours or US dollars) on one device into model size, tokens, time and cost."""
    if (hours is None) == (usd is None):
        raise ConfigError("give exactly one budget: hours or usd")
    hw = HARDWARE[hardware]
    if usd is not None:
        if not hw.usd_per_hour:
            raise ConfigError(f"{hardware} has no hourly price; give hours instead")
        hours = usd / hw.usd_per_hour
    compute = hw.peak_tflops * 1e12 * (mfu or hw.mfu) * hours * 3600
    params, tokens = chinchilla_optimal(compute, tokens_per_param)
    layers, d_model = shape_for_params(params)
    return {"hardware": hardware, "hours": hours, "cost_usd": hours * hw.usd_per_hour,
            "compute": compute, "params": params, "tokens": tokens, "n_layers": layers,
            "d_model": d_model, "memory_gb": 16 * params / 1e9}

# %% [markdown]
# Plan three hours on the reference GPU, and a $20 budget on a rented H100.

# %%
from omni.scaling.planner import plan

for budget in (plan("rtx4090-24gb", hours=3), plan("h100-80gb", usd=20)):
    print(f"{budget['hardware']:13s} {budget['hours']:4.1f} h  ${budget['cost_usd']:5.2f}   "
          f"{budget['params'] / 1e6:5.0f}M params   {budget['tokens'] / 1e9:4.1f}B tokens   "
          f"{budget['n_layers']} layers x {budget['d_model']}")

# %% [markdown]
# **Expected output**
#
# ```text
# rtx4090-24gb   3.0 h  $ 1.20      72M params    1.4B tokens   11 layers x 768
# h100-80gb      8.0 h  $20.00     308M params    6.2B tokens   18 layers x 1216
# ```
#
# The planner gives a starting point, not a promise. Measure the real speed with Chapter 08's
# benchmark, then plan again.

# %% [markdown]
# ## 8. Small experiments you can trust
#
# Scaling laws also tell you how to test ideas cheaply. Try a change on small models, and keep it
# only if it helps at several sizes. Three rules make small experiments honest:
#
# - **one change at a time:** otherwise you cannot tell which change did what.
# - **know the noise:** run the same config with a few seeds. A difference smaller than the
#   spread between seeds is not a result.
# - **sweep a range:** a learning rate tuned for one model may be wrong for the other. Compare each
#   at its own best setting.
#
# Measure the noise: the same width, three seeds.

# %%
noise_width = cfg.sweep.widths[2]
losses = [run_point(load_config(CONFIG, ["run.out_dir=../../runs", f"run.seed={seed}"]), data,
                    noise_width)["val_loss"] for seed in range(3)]
print(f"d_model {noise_width}, seeds 0 to 2: {np.round(losses, 3)}, "
      f"spread {max(losses) - min(losses):.3f}")

# %% [markdown]
# **Expected output**
#
# ```text
# d_model 64, seeds 0 to 2: [4.991 5.006 5.081], spread 0.091
# ```
#
# Any change that moves this model's loss by less than about 0.1 is lost in the noise. Chapter
# 06's ablation table had differences of that size; that is why it said small runs can mislead.

# %% [markdown]
# ## 9. Carrying settings to bigger models
#
# Our sweep used one learning rate for every width. That works over a small range. Over a large
# range, the best learning rate drifts: wider models usually want smaller steps. The
# **Maximal Update Parametrization (muP)** rescales initialization and learning rates by width, so
# the best settings for a small model stay best for a big one. Tune once on a tiny model, then
# train the big one directly. Bonus 01 shows how.

# %% [markdown]
# ## 10. The whole chapter in one command
#
# The function below runs a sweep, or reads finished sweep files, fits the law and predicts a
# bigger run. With `--check` it also trains that run and reports the error. If it stops, run the
# same command again: it continues. Add `--fresh` to start over. It goes into `summary.py`.

# %% tags=["summary"]
def main(argv=None):
    """Run a scaling sweep (or read finished ones), fit a power law, and predict a bigger run."""
    import argparse
    from pathlib import Path

    from omni.bench.harness import prepare_data
    from omni.core.config import load_config
    from omni.core.device import DEVICE
    from omni.scaling.laws import fit_power_law, predict
    from omni.scaling.sweep import load_rows, plan_point, run_point, run_sweep, width_for_compute

    parser = argparse.ArgumentParser(description="Chapter 09: scaling laws")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--fit", nargs="*", help="sweep.jsonl files to fit instead of running")
    parser.add_argument("--predict", default=None, help="compute factor to predict, like 10x")
    parser.add_argument("--check", action="store_true", help="also train the predicted run")
    parser.add_argument("--fresh", action="store_true", help="ignore rows saved by earlier runs")
    parser.add_argument("--device", default=DEVICE, help="cpu, cuda or mps (default: a GPU if any)")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    data = prepare_data(cfg)
    out = Path(cfg.run.out_dir) / cfg.run.name / "sweep.jsonl"
    rows = load_rows(args.fit) if args.fit else run_sweep(cfg, data, out, args.device, args.fresh)
    fit = fit_power_law([r["compute"] for r in rows], [r["val_loss"] for r in rows])
    factor = float(args.predict.rstrip("x")) if args.predict else cfg.sweep.predict_factor
    width = width_for_compute(cfg, data, factor * rows[-1]["compute"])
    guess = float(predict(fit, plan_point(cfg, data, width)[2]["compute"]))
    print(f"fit {fit}; predicted loss of a {factor:g}x run (d_model {width}): {guess:.3f}")
    if args.check:
        measured = run_point(cfg, data, width, args.device, out.parent / "check")["val_loss"]
        print(f"measured {measured:.3f}, error {abs(guess - measured) / measured:.1%}")

# %% [markdown]
# Run it here with the smoke config: a 3-point sweep, too short to trust, but it checks the code.

# %%
main(["--config", "configs/smoke.toml", "run.out_dir=../../runs"])

# %% [markdown]
# **Expected output** (rough numbers: the smoke runs are very short)
#
# ```text
# d_model   32        21k params    0.02M tokens   compute ...   val loss ...
# d_model   48        56k params    0.06M tokens   compute ...   val loss ...
# d_model   64       107k params    0.11M tokens   compute ...   val loss ...
# fit {...}; predicted loss of a 3x run (d_model ...): ...
# ```

# %% [markdown]
# ## Good practices and common pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | The points do not lie on a smooth curve | Several things changed between runs | Change only the width; keep data, steps per token and seed rules fixed |
# | The prediction is far off | The target is too far beyond the sweep | Predict at most about 10x past the largest run; add bigger points |
# | Two variants differ, then swap places with a new seed | The difference is noise | Measure the seed spread first; compare only bigger differences |
# | Big models do worse than the law predicts | The learning rate was tuned on small ones | Sweep the learning rate at two sizes, or use muP |
# | Losses flatten early for the largest runs | The data repeats too often | Keep repeats under about 4 epochs, or get more data |

# %% [markdown]
# ## Scale-up path
#
# - **On one GPU:** `configs/full.toml` runs the same method with widths 128 to 512 and 20 tokens
#   per parameter, on Chapter 07's cleaned data.
# - **For a real plan:** fit laws for loss against both N and D, as the Chinchilla paper did. Then
#   pick the split for your budget instead of a fixed 20.
# - **For many settings:** sweep the learning rate and batch size at two or three sizes, and fit
#   how the best values move.

# %% [markdown]
# ## Recap
#
# - Loss falls as a power law of compute, with a floor that no model can beat.
# - A sweep changes one knob, grows data with the model, and counts non-embedding parameters.
# - Five cheap runs predict the loss of a run with ten times more compute within a few percent.
# - Compute-optimal training uses about 20 tokens per parameter, and a planner turns money into a plan.
# - Small experiments need one change at a time, several seeds, and a range for each setting.

# %% [markdown]
# ## Exercises
#
# Open `exercises/exercises.py`. Try each one before you look at `solutions/solutions.py`.
#
# 1. **Warm-up:** read numbers off a scaling law.
# 2. **Core:** fit a power law yourself, with a straight line in log-log space.
# 3. **Stretch:** estimate how much repeated data is worth.
#
# ## Further reading
#
# - [Core reading list](../../docs/resources.md#14-core-reading-list-in-order): the Kaplan and
#   Chinchilla scaling-law papers.
# - [Fully open recipes](../../docs/resources.md#3-fully-open-model-recipes-weights-data-code-logs):
#   OLMo and others publish the sweeps behind their models.
#
# ## Feedback
#
# How clear was this chapter? [Answer 4 questions][feedback] (1 minute): clarity, the exercises,
# your time, and how often you re-read. Name the chapter in the form; your answers shape the
# next release.
#
# [feedback]: https://github.com/truongpx396/Omni-from-scratch/discussions/new?category=chapter-feedback
