"""`omni fetch <artifact-id>`: download and verify a boundary artifact."""

from omni.core.artifacts import fetch


def add_arguments(parser) -> None:
    """Register `omni fetch` arguments."""
    parser.add_argument("artifact_id", help="for example ch05/base-tiny")
    parser.add_argument("--dest", help="folder to put the files in (default ~/.cache/omni/<id>)")
    parser.add_argument("--mirror", help="a base URL to try before the manifest's URLs")


def run(args) -> int:
    """Fetch the artifact and print where it is."""
    path = fetch(args.artifact_id, dest=args.dest, mirror=args.mirror)
    print(f"{args.artifact_id} -> {path}")
    return 0
