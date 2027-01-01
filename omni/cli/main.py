"""`omni`: one entry point for every learner action (contracts/cli.md).

Each subcommand lives in its own small module, `omni/cli/<name>.py`, exposing
`add_arguments(parser)` and `run(args) -> int`. Commands that later chapters add are listed with
the chapter that adds them, so `omni serve` today says "available from Chapter 23".
"""

import argparse
import importlib
import sys
import traceback
from pathlib import Path

import torch

from omni.core.errors import EXIT_OK, EXIT_RESOURCE, EXIT_RUNTIME, EXIT_USAGE, OmniError

# name -> (module under omni.cli, chapter that adds it, one-line help)
COMMANDS = {
    "doctor": ("doctor", "00", "check your setup and recommend a learning track"),
    "fetch": ("fetch", "00", "download and verify a boundary artifact"),
    "data": ("data", "05", "run a data recipe (download, filter, tokenize, pack)"),
    "tok-train": ("tok_train", "02", "train a byte-pair-encoding tokenizer"),
    "train": ("train", "05", "train a stage: pretrain, sft, talker, ..."),
    "eval": ("eval", "22", "run the evaluation harness and write a report"),
    "bench": ("bench", "08", "benchmark an efficiency technique against the naive baseline"),
    "chat": ("chat", "05", "chat with a checkpoint in the terminal"),
    "serve": ("serve", "23", "serve a checkpoint with a local voice and image demo"),
    "quantize": ("quantize", "23", "make an int8 or int4 checkpoint"),
    "plan": ("plan", "09", "turn a compute budget into model size, tokens, time and cost"),
    "speedrun": ("speedrun", "24", "run the whole capstone pipeline"),
    "submit": ("submit", "24", "validate a report card and write a leaderboard entry"),
}

OOM_CHECKLIST = """Out of memory. Try these, in order, until it fits:
  1. smaller batch           (train.batch_tokens or train.batch_size)
  2. gradient accumulation   (train.grad_accum = 2, 4, 8, ...)
  3. gradient checkpointing  (train.grad_checkpointing = true)
  4. lower precision         (precision.dtype = "auto": bf16, or fp16 on older GPUs)
  5. smaller model           (model.d_model, model.n_layers)"""


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level parser with one subparser per command."""
    parser = argparse.ArgumentParser(prog="omni", description="Omni-from-Scratch command line.")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (module_name, chapter, help_text) in COMMANDS.items():
        sp = sub.add_parser(name, help=help_text, description=help_text)
        module = _load_command(module_name)
        if module is not None:
            module.add_arguments(sp)
            sp.set_defaults(handler=module.run)
        else:
            sp.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
            sp.set_defaults(handler=_not_yet(name, chapter))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the chosen command; return its exit code."""
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    # Python 3.11's argparse gives `overrides` its (empty) value at the stage name, so overrides
    # written after an option (`omni train pretrain --config c.toml optim.lr=3e-4`) come back
    # unparsed. Python 3.12 fixed this; here they join the overrides on every version.
    if extra and hasattr(args, "overrides") and not any(e.startswith("-") for e in extra):
        args.overrides = [*(args.overrides or []), *extra]
    elif extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if not getattr(args, "handler", None):
        parser.print_help()
        return EXIT_USAGE
    return run_handler(args.handler, args)


def run_handler(handler, args) -> int:
    """Run a command handler and map exceptions to the documented exit codes."""
    try:
        return int(handler(args) or EXIT_OK)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except torch.OutOfMemoryError:
        print(OOM_CHECKLIST, file=sys.stderr)
        return EXIT_RESOURCE
    except OmniError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if exc.exit_code == EXIT_RESOURCE:
            print(OOM_CHECKLIST, file=sys.stderr)
        return exc.exit_code
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():  # MPS reports OOM as a RuntimeError
            print(OOM_CHECKLIST, file=sys.stderr)
            return EXIT_RESOURCE
        traceback.print_exc()
        return EXIT_RUNTIME
    except Exception:
        traceback.print_exc()
        return EXIT_RUNTIME


def print_banner(cfg, config_path: str | Path, hardware_key: str = "rtx4090-24gb") -> None:
    """Print hardware, config path, seed, and a rough time/memory estimate."""
    from omni.core.device import describe_hardware
    from omni.core.estimate import estimate

    est = estimate(cfg, hardware_key)
    print(f"hardware : {describe_hardware()}")
    print(f"config   : {config_path}")
    print(f"seed     : {cfg.run.seed}")
    print(
        f"estimate : ~{est['minutes']} min, ~{est['memory_gb']} GB, ~US${est['cost_usd']} "
        f"on {hardware_key} ({est['params_m']}M params, {est['tokens']:,} tokens)"
    )


def _load_command(module_name: str):
    try:
        return importlib.import_module(f"omni.cli.{module_name}")
    except ModuleNotFoundError as exc:
        if exc.name == f"omni.cli.{module_name}":
            return None  # added by a later chapter
        raise


def _not_yet(name: str, chapter: str):
    def handler(_args) -> int:
        print(f"`omni {name}` is available from Chapter {chapter}.", file=sys.stderr)
        return EXIT_USAGE

    return handler


if __name__ == "__main__":
    sys.exit(main())
