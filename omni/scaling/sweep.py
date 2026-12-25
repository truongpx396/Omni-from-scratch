# GENERATED from chapters/ch09_scaling/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch09_scaling (see its README for the explanation)."""

import copy
import json
import time
from pathlib import Path

import torch

from omni.bench.harness import build_model
from omni.core.seed import seed_everything
from omni.train.loop import batch_size, train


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


def run_point(cfg, data, d_model, device="cpu"):
    """Train one sweep model; return its row with val_loss and seconds added."""
    c, model, row = plan_point(cfg, data, d_model)
    start = time.perf_counter()
    result = train(model, data, c, device=device)
    return {**row, "val_loss": result["val_loss"], "seconds": round(time.perf_counter() - start, 1)}


def run_sweep(cfg, data, out_file=None, device="cpu"):
    """Run every width in sweep.widths; print and return the rows, and write them to out_file."""
    rows = []
    if out_file:
        Path(out_file).unlink(missing_ok=True)  # a new sweep starts a new file
    for d_model in cfg.sweep.widths:
        rows.append(run_point(cfg, data, d_model, device))
        print(format_row(rows[-1]))
        if out_file:
            Path(out_file).parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")
    return rows


def format_row(row):
    """One readable line for a sweep row."""
    return (f"d_model {row['d_model']:4d}   {row['params'] / 1e3:7.0f}k params   "
            f"{row['tokens'] / 1e6:5.2f}M tokens   compute {row['compute']:.2e}   "
            f"val loss {row['val_loss']:.3f}")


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
