"""`omni train <stage> --config FILE [section.key=value ...] [--resume PATH]`."""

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
    stage.run(cfg, resume=args.resume)
    return 0
