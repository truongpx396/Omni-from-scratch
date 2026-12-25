"""`omni serve --ckpt PATH [--port 8000] [--host 127.0.0.1] [--quant none|int8|int4]` (Chapter 23).

Serves a checkpoint behind the local demo page and the protocol in contracts/serving-api.md. It
binds to 127.0.0.1 by default and has no login: it is for your own computer.
"""

import sys
from pathlib import Path

from omni.core.errors import ConfigError

LOCAL = {"127.0.0.1", "localhost", "::1"}


def add_arguments(parser) -> None:
    """Options of `omni serve`."""
    parser.add_argument("--ckpt", required=True, help="a checkpoint folder, or artifact:<id>")
    parser.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    parser.add_argument("--host", default="127.0.0.1", help="address to bind (default 127.0.0.1)")
    parser.add_argument(
        "--quant",
        choices=["none", "int8", "int4"],
        default="none",
        help="quantize the language model's weights when loading",
    )
    parser.add_argument(
        "--duplex",
        action="store_true",
        help="full duplex with Chapter 18's model (not served yet; see Chapter 23)",
    )


def build(args):
    """(app, bundle): load the checkpoint, quantize it if asked, and create the app."""
    from omni.eval.harness import load_bundle
    from omni.infer.quant import quantize_model
    from omni.infer.server import create_app

    if args.duplex:
        raise ConfigError(
            "full-duplex serving is not part of this server yet: it serves half "
            "duplex with barge-in. Chapter 18's notebook runs the duplex model."
        )
    ckpt = Path(args.ckpt)
    if args.ckpt.startswith("artifact:"):
        from omni.core.artifacts import fetch

        ckpt = fetch(args.ckpt.removeprefix("artifact:"))
    bundle = load_bundle(ckpt)
    if bundle.kind not in ("text", "chat", "speech-out"):
        raise ConfigError(f"omni serve takes text, chat or speech-out models, not {bundle.kind}")
    if args.quant != "none":
        quantize_model(
            bundle.model.thinker if bundle.kind == "speech-out" else bundle.model,
            args.quant,
            group=128,
        )
    app = create_app(
        bundle.model, bundle.tok, bundle.kind, run_id=ckpt.parent.parent.name, quant=args.quant
    )
    return app, bundle


def run(args) -> int:
    """Start the server (needs the serve group: uv sync --group serve)."""
    try:
        import uvicorn
    except ImportError as missing:
        raise ConfigError("omni serve needs the serve group: uv sync --group serve") from missing
    if args.host not in LOCAL:
        print(
            f"WARNING: binding to {args.host} exposes this unauthenticated server to your "
            "network. Use 127.0.0.1 unless you know why not.",
            file=sys.stderr,
        )
    app, bundle = build(args)
    print(f"serving a {bundle.kind} model on http://{args.host}:{args.port}  (Ctrl+C stops)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0
