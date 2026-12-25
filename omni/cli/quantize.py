"""`omni quantize --ckpt PATH --mode int8|int4 [--group 128] [--out DIR]` (Chapter 23).

Writes a weight-only quantized copy of a text or chat checkpoint. The folder keeps the config and
tokenizer, plus `quant.json`, so `omni eval` and `omni chat`-style loaders rebuild the same layers.
"""

import json
import shutil
from pathlib import Path

from omni.core.errors import ConfigError


def add_arguments(parser) -> None:
    """Options of `omni quantize`."""
    parser.add_argument("--ckpt", required=True, help="a text or chat checkpoint folder")
    parser.add_argument("--mode", choices=["int8", "int4"], required=True, help="bits per weight")
    parser.add_argument("--group", type=int, default=128, help="int4 group size (default 128)")
    parser.add_argument("--out", default=None, help="output folder (default: <ckpt>-<mode>)")


def run(args) -> int:
    """Quantize, save, and report the size change."""
    from omni.core.checkpoint import save_checkpoint
    from omni.eval.harness import load_bundle
    from omni.infer.quant import model_bytes, quantize_model

    ckpt = Path(args.ckpt)
    bundle = load_bundle(ckpt)
    if bundle.kind not in ("text", "chat"):
        raise ConfigError(f"omni quantize takes text or chat models, not {bundle.kind}")
    before = model_bytes(bundle.model)
    model = quantize_model(bundle.model, args.mode, args.group)
    out = Path(args.out) if args.out else ckpt.with_name(f"{ckpt.name}-{args.mode}")
    save_checkpoint(out, model, config=bundle.cfg)
    shutil.copy(ckpt / "tokenizer.json", out / "tokenizer.json")
    (out / "quant.json").write_text(
        json.dumps({"mode": args.mode, "group": args.group}), encoding="utf-8"
    )
    print(f"{before / 2**20:.2f} MB -> {model_bytes(model) / 2**20:.2f} MB; saved to {out}")
    return 0
