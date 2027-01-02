# GENERATED from chapters/ch05_pretraining/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch05_pretraining (see its README for the explanation)."""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from omni.core.checkpoint import load_checkpoint, save_checkpoint
from omni.core.device import DEVICE
from omni.core.logging import RunLogger
from omni.train.schedules import lr_at


def identity(model):
    """Return the model unchanged (the default for wrap_model and compile_model)."""
    return model


def default_optimizer(model, cfg):
    """AdamW, with weight decay on matrices only (not on biases or norm weights)."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.optim.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.optim.lr, betas=tuple(cfg.optim.betas))


def no_step_hook(step, metrics):
    """Do nothing after a step (the default on_step)."""


class NoScaler:
    """Loss scaling that does nothing (the default). Chapter 08's fp16 uses torch's GradScaler."""

    def scale(self, loss):
        """The loss, unchanged."""
        return loss

    def unscale_(self, optimizer):
        """Nothing to undo."""

    def step(self, optimizer):
        """A plain optimizer step."""
        optimizer.step()

    def update(self):
        """Nothing to adapt."""


@dataclass
class TrainHooks:
    """Extension points with no-op defaults; later chapters fill them in (research R3)."""

    wrap_model: Callable = identity  # Chapter 10: distributed wrappers
    build_optimizer: Callable = default_optimizer  # Chapter 08: Muon + AdamW
    autocast: Callable = field(default=contextlib.nullcontext)  # Chapter 08: bf16
    compile_model: Callable = identity  # Chapter 08: torch.compile
    on_step: Callable = no_step_hook  # anything that watches training
    scaler: object = field(default_factory=NoScaler)  # Chapter 08: fp16 loss scaling


def batch_size(cfg):
    """Sequences per micro-batch: train.batch_size, or batch_tokens / seq_len."""
    return cfg.train.batch_size or max(1, cfg.train.batch_tokens // cfg.data.seq_len)


@torch.no_grad()
def evaluate(model, data, cfg, hooks=None, device=DEVICE):
    """Mean next-token loss over eval.iters validation batches."""
    hooks = hooks or TrainHooks()
    model.eval()
    losses = []
    for _ in range(cfg.eval.iters):
        x, y = data.get_batch("val", batch_size(cfg), cfg.data.seq_len, device)
        with hooks.autocast():
            losses.append(model(x, y)[1].item())
    model.train()
    return sum(losses) / len(losses)


def train_step(model, opt, data, cfg, hooks, device=DEVICE):
    """One optimizer update over train.grad_accum micro-batches; returns the mean loss."""
    total = 0.0
    for _ in range(cfg.train.grad_accum):
        x, y = data.get_batch("train", batch_size(cfg), cfg.data.seq_len, device)
        with hooks.autocast():
            _, loss = model(x, y)
        hooks.scaler.scale(loss / cfg.train.grad_accum).backward()
        total += loss.item() / cfg.train.grad_accum
    hooks.scaler.unscale_(opt)  # clip the real gradients, not scaled ones
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
    hooks.scaler.step(opt)  # fp16: skips the update if a gradient overflowed
    hooks.scaler.update()
    opt.zero_grad(set_to_none=True)
    return total


def train(model, data, cfg, hooks=None, run_dir=None, resume=None, device=DEVICE):
    """Train `model` on `data` for train.max_steps steps. Returns a summary dict."""
    hooks = hooks or TrainHooks()
    model = hooks.compile_model(hooks.wrap_model(model.to(device)))
    opt = hooks.build_optimizer(model, cfg)
    start = load_checkpoint(resume, model, opt)["step"] if resume else 0
    log = RunLogger(run_dir, cfg.log.every_steps, cfg.log.backend) if run_dir else None
    losses, metrics = [], {}
    model.train()
    try:
        for step in range(start, cfg.train.max_steps):
            lr = lr_at(step, cfg.optim.lr, cfg.optim.warmup_steps, cfg.train.max_steps,
                       cfg.optim.schedule)
            for group in opt.param_groups:
                group["lr"] = lr
            losses.append(train_step(model, opt, data, cfg, hooks, device))
            metrics = {"loss": losses[-1], "lr": lr}
            evaluate_now = (step + 1) % cfg.eval.every_steps == 0 or step + 1 == cfg.train.max_steps
            if evaluate_now:
                metrics["val_loss"] = evaluate(model, data, cfg, hooks, device)
            save_now = cfg.train.save_every and (step + 1) % cfg.train.save_every == 0
            if run_dir and (evaluate_now or save_now):
                save_checkpoint(run_dir / "checkpoints" / "last", model, opt, step=step + 1,
                                config=cfg)
            if log:
                log.log(step + 1, **metrics)
            hooks.on_step(step, metrics)
    finally:  # close the log even if training is interrupted
        if log:
            log.close()
    return {"losses": losses, "first_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None, "val_loss": metrics.get("val_loss")}
