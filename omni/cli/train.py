"""`omni train <stage> --config FILE [section.key=value ...] [--resume PATH]`."""

import importlib.util

from omni.core.config import load_config
from omni.train import stages


def add_arguments(parser) -> None:
    """Register `omni train` arguments."""
    parser.add_argument("stage", help="for example pretrain, sft, talker")
    parser.add_argument("--config", required=True, help="a TOML stage config")
    parser.add_argument("--resume", help="a checkpoint folder to continue from")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")


def run(args) -> int:
    """Load the config, print the banner, and run the stage."""
    from omni.cli.main import print_banner  # avoid an import cycle at module load

    cfg = load_config(args.config, args.overrides)
    cfg.train.stage = args.stage
    stage = stages.load_stage(args.stage)
    print_banner(cfg, args.config)
    stage.run(cfg, resume=args.resume, **stage_extras(stage, cfg))
    return 0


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
