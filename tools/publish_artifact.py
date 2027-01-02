"""Fill an artifact's entry in artifacts/manifest.toml after its reference run.

Usage:
    python tools/publish_artifact.py ch06/modern-base runs/ch06-full/checkpoints/last \\
        --url hf://<org>/omni-ch06-modern-base --data-version fineweb-edu-sample@<revision>
    python tools/publish_artifact.py ... --verify      # then download it back and check every file

Upload the folder's files to the URL first (for example with `huggingface-cli upload`); the tool
prints the exact file list. It hashes every top-level file (SHA-256 and size), refuses pickle files,
reads `config.resolved.toml` for `config_sha`, and rewrites only this artifact's block of the
manifest: other entries and comments stay as they are.

The optimizer state (`state.safetensors`) is left out unless `--with-optimizer-state` is given:
learners start later chapters from the weights, and the optimizer state is twice their size. Keep
it for checkpoints that must resume exactly, such as speedrun stages.
"""

import argparse
import datetime as dt
import hashlib
import json
import sys
import tempfile
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "artifacts" / "manifest.toml"
PICKLE_SUFFIXES = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
OPTIMIZER_STATE = "state.safetensors"
# Keys written first, in this order; any other keys of the entry follow in their original order.
ORDER = [
    "id",
    "kind",
    "produced_by",
    "description",
    "license",
    "status",
    "publish_task",
    "published",
    "config_sha",
    "data_version",
    "urls",
    "files",
]


def sha256(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_files(folder: Path, with_optimizer_state: bool = False) -> list[dict]:
    """[{name, sha256, bytes}] for the folder's top-level files, in name order."""
    files = []
    for path in sorted(folder.iterdir()):
        if path.is_dir() or path.name.startswith(".") or path.suffix == ".part":
            continue
        if path.name == OPTIMIZER_STATE and not with_optimizer_state:
            continue
        if path.suffix in PICKLE_SUFFIXES:
            raise SystemExit(f"error: {path.name} is a pickle file; weights must be safetensors")
        files.append({"name": path.name, "sha256": sha256(path), "bytes": path.stat().st_size})
    if not files:
        raise SystemExit(f"error: no files to publish in {folder}")
    return files


def config_sha(folder: Path) -> str | None:
    """The run's config hash, if its resolved config is there.

    `save_resolved` writes `cfg.to_toml()`, and `omni.core.config.config_sha` hashes that same text,
    so hashing the file's text gives the same value (line endings read back as on the run).
    """
    resolved = folder / "config.resolved.toml"
    if not resolved.exists():
        return None
    return hashlib.sha256(resolved.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def toml_value(value, indent: str = "") -> str:
    """A TOML value: strings, numbers, booleans, lists of those, or lists of flat tables."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)  # a valid TOML basic string
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        rows = [
            indent + "  { " + ", ".join(f"{k} = {toml_value(v)}" for k, v in row.items()) + " },"
            for row in value
        ]
        return "[\n" + "\n".join(rows) + "\n" + indent + "]"
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {value!r} as TOML")


def format_entry(entry: dict) -> str:
    """One [[artifact]] block."""
    keys = [k for k in ORDER if k in entry] + [k for k in entry if k not in ORDER]
    return "[[artifact]]\n" + "".join(f"{k} = {toml_value(entry[k])}\n" for k in keys)


def replace_entry(text: str, artifact_id: str, entry: dict) -> str:
    """The manifest text with the block of `artifact_id` replaced by `entry`."""
    parts = text.split("[[artifact]]\n")
    for i, block in enumerate(parts[1:], start=1):
        body, sep, rest = block.partition("\n\n")
        if tomllib.loads(body).get("id") == artifact_id:
            new = format_entry(entry)[len("[[artifact]]\n") :].rstrip("\n")
            parts[i] = new + (sep + rest if sep else "\n")
            return "[[artifact]]\n".join(parts)
    raise SystemExit(f"error: {artifact_id!r} is not in the manifest")


def publish(
    artifact_id,
    folder,
    urls,
    data_version=None,
    with_optimizer_state=False,
    manifest=MANIFEST,
    today=None,
) -> dict:
    """Update the manifest entry of `artifact_id` from `folder`; return the new entry."""
    folder, manifest = Path(folder), Path(manifest)
    text = manifest.read_text(encoding="utf-8")
    entries = {a["id"]: a for a in tomllib.loads(text).get("artifact", [])}
    if artifact_id not in entries:
        pending = sorted(k for k, a in entries.items() if a.get("status") == "pending")
        raise SystemExit(f"error: {artifact_id!r} is not in {manifest}; pending: {pending}")
    entry = dict(entries[artifact_id])
    entry.update(
        status="published",
        published=str(today or dt.date.today()),
        urls=list(urls),
        files=artifact_files(folder, with_optimizer_state),
    )
    sha = config_sha(folder)
    if sha:
        entry["config_sha"] = sha
    if data_version:
        entry["data_version"] = data_version
    new_text = replace_entry(text, artifact_id, entry)
    written = {a["id"]: a for a in tomllib.loads(new_text)["artifact"]}  # must still parse
    if written.get(artifact_id, {}).get("files") != entry["files"] or len(written) != len(entries):
        raise SystemExit("error: the updated manifest does not match; nothing was written")
    manifest.write_text(new_text, encoding="utf-8")
    return entry


def verify(artifact_id, manifest=MANIFEST) -> Path:
    """Download the artifact back with `omni fetch` into a temporary folder; checksums match."""
    sys.path.insert(0, str(REPO_ROOT))
    from omni.core.artifacts import fetch

    return fetch(artifact_id, dest=tempfile.mkdtemp(prefix="omni-verify-"), manifest_path=manifest)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Fill an artifact's manifest entry after its run.")
    parser.add_argument("artifact_id", help="an id in artifacts/manifest.toml (ch06/modern-base)")
    parser.add_argument("folder", type=Path, help="the checkpoint or dataset folder to publish")
    parser.add_argument(
        "--url",
        action="append",
        required=True,
        help="where the files are uploaded (hf://org/repo, https://..., file://...);"
        " repeat for mirrors",
    )
    parser.add_argument("--data-version", help="the data it was trained on, e.g. name@revision")
    parser.add_argument(
        "--with-optimizer-state",
        action="store_true",
        help="also publish state.safetensors, so training can resume from it",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help=argparse.SUPPRESS)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="download it back from the URL and check every checksum",
    )
    args = parser.parse_args(argv)
    entry = publish(
        args.artifact_id,
        args.folder,
        args.url,
        args.data_version,
        args.with_optimizer_state,
        args.manifest,
    )
    size = sum(f["bytes"] for f in entry["files"]) / 2**20
    print(f"{args.artifact_id}: {len(entry['files'])} files, {size:.1f} MB, in {args.manifest}")
    for f in entry["files"]:
        print(f"  {f['name']}  {f['bytes']:>12,} bytes  sha256 {f['sha256'][:16]}...")
    if args.verify:
        print(f"verified: downloaded and checked into {verify(args.artifact_id, args.manifest)}")
    print(
        "Next: reference_log.jsonl and outputs.md in the chapter's expected/, the chapter's rows "
        'in docs/targets.md, then status = "verified" in its chapter.toml '
        "(see dev/reference-runs.md)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
