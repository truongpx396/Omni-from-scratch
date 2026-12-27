"""`omni train <stage> --config FILE [section.key=value ...] [--resume PATH|auto]`.

`--resume auto` continues from `runs/<run.name>/checkpoints/last` when it exists, and starts fresh
otherwise. So the same command both starts a long run and continues it after a stop.

Distributed training (Chapter 10): `--simulate N` runs N CPU processes joined by gloo; under
`torchrun`, a config whose `parallel.strategy` is not `single` trains as one rank of the group.
"""

import importlib.util
import os
from pathlib import Path

from omni.core.checkpoint import find_checkpoint
from omni.core.config import load_config
from omni.core.errors import ConfigError
from omni.train import stages


def add_arguments(parser) -> None:
    """Register `omni train` arguments."""
    parser.add_argument("stage", help="for example pretrain, sft, talker")
    parser.add_argument("--config", required=True, help="a TOML stage config")
    parser.add_argument(
        "--resume", help="a checkpoint folder to continue from, or `auto` (this run's last one)"
    )
    parser.add_argument(
        "--simulate", type=int, metavar="N", help="train as N CPU processes joined by gloo"
    )
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")


def run(args) -> int:
    """Load the config, print the banner, and run the stage."""
    from omni.cli.main import print_banner  # avoid an import cycle at module load

    cfg = load_config(args.config, args.overrides)
    cfg.train.stage = args.stage
    stage = stages.load_stage(args.stage)
    print_banner(cfg, args.config)
    if args.simulate or cfg.parallel.strategy != "single":
        return run_distributed(args, cfg)
    stage.run(cfg, resume=resolve_resume(args.resume, cfg), **stage_extras(stage, cfg))
    return 0


def run_distributed(args, cfg) -> int:
    """Train as several ranks: simulated on the CPU, or as one rank started by torchrun."""
    if not importlib.util.find_spec("omni.train.distributed.launch"):
        raise ConfigError("distributed training is added in Chapter 10")
    import torch
    import torch.distributed as dist

    from omni.train.distributed.launch import run_rank, simulate

    overrides = [*args.overrides, f"train.stage={args.stage}"]
    if args.resume:
        raise ConfigError("--resume is not supported for distributed runs yet")
    if args.simulate:
        losses = simulate(run_rank, args.simulate, args.config, overrides, timeout=24 * 3600)
    elif "RANK" in os.environ:  # started by torchrun
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        try:
            losses = [run_rank(dist.get_rank(), dist.get_world_size(), args.config, overrides)]
        finally:
            dist.destroy_process_group()
    else:
        raise ConfigError(
            f"parallel.strategy = {cfg.parallel.strategy!r} needs several processes: add "
            "--simulate N (CPU), or start with "
            "torchrun --nproc-per-node N -m omni.cli.main train ..."
        )
    print(f"final loss by rank: {[round(x, 4) for x in losses]}")
    return 0


def resolve_resume(resume: str | None, cfg) -> str | None:
    """`auto` -> this run's last checkpoint if there is one (else None); anything else unchanged."""
    if resume != "auto":
        return resume
    if not cfg.run.name:
        raise ConfigError("--resume auto needs run.name, so it knows which run to continue")
    found = find_checkpoint(Path(cfg.run.out_dir) / cfg.run.name / "checkpoints" / "last")
    print(f"resume: {found or 'no checkpoint yet, starting fresh'}")
    return str(found) if found else None


def stage_extras(stage, cfg) -> dict:
    """Hooks from Chapter 08 and a GPU device, for stages whose run() accepts them."""
    import inspect

    import torch

    params = inspect.signature(stage.run).parameters
    extras = {}
    if "device" in params:
        extras["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if "hooks" in params and importlib.util.find_spec("omni.train.hooks"):
        from omni.train.hooks import hooks_from_config

        extras["hooks"] = hooks_from_config(cfg, extras.get("device", "cpu"))
    return extras
