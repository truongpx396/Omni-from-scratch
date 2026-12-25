"""`omni train <stage> --config FILE [section.key=value ...] [--resume PATH|auto]`.

`--resume auto` continues from `runs/<run.name>/checkpoints/last` when it exists, and starts fresh
otherwise. So the same command both starts a long run and continues it after a stop.
"""

import importlib.util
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
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")


def run(args) -> int:
    """Load the config, print the banner, and run the stage."""
    from omni.cli.main import print_banner  # avoid an import cycle at module load

    cfg = load_config(args.config, args.overrides)
    cfg.train.stage = args.stage
    stage = stages.load_stage(args.stage)
    print_banner(cfg, args.config)
    stage.run(cfg, resume=resolve_resume(args.resume, cfg), **stage_extras(stage, cfg))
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
