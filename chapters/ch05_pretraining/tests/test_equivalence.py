"""Equivalence tests: resuming equals not stopping; default hooks equal a plain training loop."""

import torch

from omni.nn.gpt import GPT, GPTConfig
from omni.train.loop import TrainHooks, default_optimizer, train
from omni.train.schedules import lr_at


def fresh(cfg):
    """A new model with the same starting weights every time."""
    torch.manual_seed(0)
    return GPT(GPTConfig.from_config(cfg))


class Interrupted(Exception):
    """Raised by a hook to simulate a crash."""


def stop_after_step_10(step, metrics):
    """A hook that interrupts training right after step 10 (just after its checkpoint)."""
    if step + 1 == 10:
        raise Interrupted


def test_resumed_run_equals_uninterrupted_run(tiny):
    cfg, data, root = tiny["cfg"], tiny["data"], tiny["dir"]
    torch.manual_seed(123)
    full = train(fresh(cfg), data, cfg, run_dir=root / "full")

    torch.manual_seed(123)
    try:
        train(fresh(cfg), data, cfg, TrainHooks(on_step=stop_after_step_10), root / "first")
    except Interrupted:
        pass
    torch.manual_seed(999)  # scramble: resume must restore the random state
    resumed = train(fresh(cfg), data, cfg, run_dir=root / "second",
                    resume=root / "first" / "checkpoints" / "last")
    assert resumed["losses"] == full["losses"][10:]
    assert resumed["final_loss"] == full["final_loss"]


def test_default_hooks_match_a_plain_loop(tiny):
    cfg, data = tiny["cfg"], tiny["data"]
    torch.manual_seed(5)
    hooked = train(fresh(cfg), data, cfg, hooks=TrainHooks())["losses"]

    torch.manual_seed(5)
    model = fresh(cfg)
    opt = default_optimizer(model, cfg)
    plain = []
    for step in range(cfg.train.max_steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg.optim.lr, cfg.optim.warmup_steps, cfg.train.max_steps,
                                cfg.optim.schedule)
        x, y = data.get_batch("train", cfg.train.batch_size, cfg.data.seq_len)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        plain.append(loss.item())
        if (step + 1) % cfg.eval.every_steps == 0 or step + 1 == cfg.train.max_steps:
            for _ in range(cfg.eval.iters):  # evaluation draws batches too; keep RNG in step
                data.get_batch("val", cfg.train.batch_size, cfg.data.seq_len)
    assert hooked == plain


def test_hooks_are_called(tiny):
    cfg, data = tiny["cfg"], tiny["data"]
    seen = []
    hooks = TrainHooks(on_step=lambda step, metrics: seen.append(step))
    train(fresh(cfg), data, cfg, hooks=hooks)
    assert seen == list(range(cfg.train.max_steps))
