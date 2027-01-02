# GENERATED from chapters/ch10_distributed/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch10_distributed (see its README for the explanation)."""

import contextlib
import dataclasses
import os
import queue
import shutil
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from omni.core.errors import ConfigError


def _entry(rank, world, store_path, fn, args, results):
    """Join the process group, run fn, and report its result."""
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
    torch.set_num_threads(1)  # several processes share the CPU: one thread each, no thrashing
    if sys.platform != "win32":  # talk over loopback: a hostname lookup can stall for minutes
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    store = dist.FileStore(store_path, world)  # a network store waits on name lookups too
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world)
    try:
        results.put((rank, fn(rank, world, *args)))
    finally:
        dist.destroy_process_group()


@contextlib.contextmanager
def main_script_hidden():
    """Hide the running script from multiprocessing, so new processes do not run it again."""
    main = sys.modules["__main__"]
    path = main.__dict__.pop("__file__", None)
    try:
        yield
    finally:
        if path is not None:
            main.__file__ = path


def simulate(fn, world_size=2, *args, timeout=300):
    """Run fn(rank, world_size, *args) in CPU processes joined by gloo; results by rank."""
    ctx, folder = mp.get_context("spawn"), tempfile.mkdtemp(prefix="omni-simulate-")
    results, store = ctx.Queue(), os.path.join(folder, "store")
    procs = [ctx.Process(target=_entry, args=(r, world_size, store, fn, args, results))
             for r in range(world_size)]
    with main_script_hidden():  # a script such as this chapter's main.py has no main guard
        for p in procs:
            p.start()
    out, deadline = {}, time.monotonic() + timeout
    try:
        while len(out) < world_size:
            try:
                rank, value = results.get(timeout=1.0)
                out[rank] = value
            except queue.Empty:  # stop at once if a rank crashed, instead of waiting out timeout
                if any(p.exitcode not in (None, 0) for p in procs) or time.monotonic() > deadline:
                    codes = [p.exitcode for p in procs]
                    for p in procs:
                        p.kill()
                    raise RuntimeError(f"a process failed or hung: exit codes {codes}") from None
    finally:
        for p in procs:
            p.join(timeout=60)
        shutil.rmtree(folder, ignore_errors=True)
    return [out[r] for r in range(world_size)]


def collectives_demo(rank, world):
    """What each rank holds after each collective, starting from rank-dependent tensors."""
    x = torch.tensor([1.0, 2.0]) + 2 * rank
    reduced = x.clone()
    dist.all_reduce(reduced)
    gathered = torch.empty(2 * world)
    dist.all_gather_into_tensor(gathered, x)
    scattered = torch.empty(2)
    dist.reduce_scatter_tensor(scattered, torch.arange(1.0, 2 * world + 1) + 4 * rank)
    swapped = torch.empty(world)
    dist.all_to_all_single(swapped, torch.arange(world, dtype=torch.float) + 10 * rank)
    return {"all-reduce": reduced.tolist(), "all-gather": gathered.tolist(),
            "reduce-scatter": scattered.tolist(), "all-to-all": swapped.tolist()}


def distributed_hooks(config, base):
    """base, with wrap_model (and build_optimizer) set for parallel.strategy."""
    strategy = config.parallel.strategy
    if strategy == "single":
        return base
    from omni.train.distributed.ddp import data_parallel
    from omni.train.distributed.fsdp import fully_sharded, gather_on_save, gather_optimizer_on_save
    if strategy == "ddp":
        return dataclasses.replace(base, wrap_model=lambda m: data_parallel(base.wrap_model(m)))
    if strategy == "fsdp":
        return dataclasses.replace(
            base, wrap_model=lambda m: gather_on_save(fully_sharded(base.wrap_model(m))),
            build_optimizer=lambda m, c: gather_optimizer_on_save(base.build_optimizer(m, c)))
    raise ConfigError(f"parallel.strategy = {strategy!r} is not available in the training loop; "
                      "use single, ddp or fsdp (expert parallelism: see Chapter 10, bonus 02)")


class HalfBatch:
    """Data for the check: this rank's slice of one fixed batch (all of it when world is 1)."""

    def __init__(self, rank, world):
        torch.manual_seed(5)
        self.x, self.y = torch.randn(8, 6), torch.randn(8, 1)
        self.mine = slice(8 // world * rank, 8 // world * (rank + 1))

    def get_batch(self, split, batch_size, seq_len, device="cpu"):
        """The same slice every time."""
        return self.x[self.mine], self.y[self.mine]


class Regression(torch.nn.Module):
    """A tiny model with the loop's interface: model(x, y) -> (prediction, loss)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(),
                                       torch.nn.Linear(16, 1))

    def forward(self, x, y):
        """Mean squared error of the prediction."""
        out = self.net(x)
        return out, torch.nn.functional.mse_loss(out, y)


def loop_matches_single(rank, world, strategy):
    """True if 5 steps of Chapter 05's loop with distributed_hooks equal one process's 5 steps."""
    from omni.core.config import Config
    from omni.train.loop import TrainHooks, train

    cfg = Config()
    cfg.train.max_steps, cfg.train.batch_size, cfg.eval.every_steps, cfg.eval.iters = 5, 8, 5, 1
    cfg.optim.warmup_steps, cfg.optim.schedule, cfg.optim.lr = 0, "constant", 0.01
    single = Regression()
    expected = train(single, HalfBatch(0, 1), cfg, device="cpu")["losses"]  # gloo: CPU tensors
    cfg.parallel.strategy = strategy
    model = Regression()
    hooks = distributed_hooks(cfg, TrainHooks())
    mine = train(model, HalfBatch(rank, world), cfg, hooks, device="cpu")["losses"]
    mine = torch.tensor(mine)
    dist.all_reduce(mine)  # each rank's loss covers half the batch: average them
    return torch.allclose(mine / world, torch.tensor(expected), atol=1e-5)


def run_rank(rank, world, config_path, overrides=()):
    """Train config_path's stage as one rank of world; returns this rank's final loss."""
    from omni.core.config import load_config
    from omni.train import stages
    from omni.train.hooks import hooks_from_config

    cfg = load_config(config_path, list(overrides))
    cfg.run.seed += rank  # different batches on each rank; the weights start equal anyway
    if rank:
        cfg.run.name = f"{cfg.run.name}-rank{rank}"
    on_gpu = dist.get_backend() == "nccl"  # gloo (--simulate, or no GPU) joins CPU processes
    device = f"cuda:{rank % torch.cuda.device_count()}" if on_gpu else "cpu"
    if on_gpu:  # FSDP's device mesh uses the current GPU: without this, every rank shares GPU 0
        torch.cuda.set_device(device)
    hooks = distributed_hooks(cfg, hooks_from_config(cfg, device))
    summary = stages.load_stage(cfg.train.stage).run(cfg, hooks=hooks, device=device)
    return summary["final_loss"]
