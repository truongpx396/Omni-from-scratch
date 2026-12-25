"""Download and verify boundary artifacts (contracts/artifact-manifest.md).

`fetch("ch05/base-tiny")` reads `artifacts/manifest.toml`, downloads every file of that artifact,
checks its SHA-256, and returns the folder (default `~/.cache/omni/<id>/`).

- Downloads resume: a partial file is kept as `<name>.part` and continued next time.
- URLs are tried in order, so later ones act as mirrors. `--mirror URL` is tried first.
- Supported URL schemes: https://, http://, file://, and hf://<org>/<repo> (Hugging Face Hub).
- Weights must be `.safetensors`. Pickle formats can run code when loaded, so they are refused.
"""

import hashlib
import os
import shutil
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

from omni.core.errors import ArtifactError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "artifacts" / "manifest.toml"
PICKLE_SUFFIXES = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
CHUNK = 1 << 20


@dataclass
class ArtifactFile:
    """One file of an artifact."""

    name: str
    sha256: str
    bytes: int = 0


@dataclass
class Artifact:
    """One downloadable artifact from the manifest."""

    id: str
    kind: str
    urls: list[str]
    files: list[ArtifactFile]
    license: str = ""
    produced_by: str = ""
    description: str = ""
    extra: dict = field(default_factory=dict)


def cache_dir() -> Path:
    """Where artifacts are stored: $OMNI_CACHE, or ~/.cache/omni."""
    return Path(os.environ.get("OMNI_CACHE", Path.home() / ".cache" / "omni"))


def load_manifest(path: str | Path | None = None) -> dict[str, Artifact]:
    """Parse the manifest into {id: Artifact}."""
    path = Path(path) if path else DEFAULT_MANIFEST
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    artifacts = {}
    for entry in raw.get("artifact", []):
        files = [ArtifactFile(**f) for f in entry.get("files", [])]
        known = {"id", "kind", "urls", "files", "license", "produced_by", "description"}
        artifacts[entry["id"]] = Artifact(
            id=entry["id"],
            kind=entry.get("kind", ""),
            urls=list(entry.get("urls", [])),
            files=files,
            license=entry.get("license", ""),
            produced_by=entry.get("produced_by", ""),
            description=entry.get("description", ""),
            extra={k: v for k, v in entry.items() if k not in known},
        )
    return artifacts


def fetch(
    artifact_id: str,
    dest: str | Path | None = None,
    mirror: str | None = None,
    manifest_path: str | Path | None = None,
) -> Path:
    """Download (or reuse) every file of an artifact, verify checksums, return the folder."""
    artifacts = load_manifest(manifest_path)
    if artifact_id not in artifacts:
        raise ArtifactError(f"unknown artifact {artifact_id!r}; see artifacts/manifest.toml")
    art = artifacts[artifact_id]
    if art.extra.get("status") == "pending" or not art.files:
        raise ArtifactError(
            f"{artifact_id} is not published yet: its reference run is pending (task "
            f"{art.extra.get('publish_task', '?')}, see {art.produced_by}'s expected/PENDING). "
            "Run that chapter's full config yourself, or use its smoke config."
        )
    for f in art.files:
        if Path(f.name).suffix in PICKLE_SUFFIXES:
            raise ArtifactError(
                f"{artifact_id}: {f.name} is a pickle file. Weights must be stored as safetensors."
            )
    dest = Path(dest) if dest else cache_dir() / artifact_id
    dest.mkdir(parents=True, exist_ok=True)
    urls = ([mirror] if mirror else []) + art.urls
    for f in art.files:
        _fetch_file(artifact_id, f, urls, dest)
    return dest


def _fetch_file(artifact_id: str, f: ArtifactFile, urls: list[str], dest: Path) -> None:
    target = dest / f.name
    if target.exists() and _sha256(target) == f.sha256:
        return  # already downloaded and verified
    errors = []
    for base in urls:
        try:
            _download(_file_url(base, f.name), target.with_name(target.name + ".part"))
        except (OSError, urllib.error.URLError) as exc:
            errors.append(f"{base}: {exc}")
            continue
        part = target.with_name(target.name + ".part")
        if _sha256(part) != f.sha256:
            part.unlink()
            errors.append(f"{base}: checksum mismatch for {f.name}")
            continue
        part.replace(target)
        return
    raise ArtifactError(
        f"{artifact_id}: could not get a verified copy of {f.name}.\n  "
        + "\n  ".join(errors)
        + "\nRetry later, or pass --mirror URL to use another copy."
    )


def _file_url(base: str, name: str) -> str:
    if base.startswith("hf://"):
        repo = base[len("hf://") :].strip("/")
        return f"https://huggingface.co/{repo}/resolve/main/{name}"
    return base.rstrip("/") + "/" + name


def _download(url: str, part: Path) -> None:
    """Download url into `part`, continuing from its current size if it exists."""
    offset = part.stat().st_size if part.exists() else 0
    if offset:
        print(f"{part.name}: resuming at byte {offset}", file=sys.stderr)
    parsed = urlparse(url)
    if parsed.scheme == "file":
        source = Path(unquote(parsed.path.lstrip("/") if os.name == "nt" else parsed.path))
        with open(source, "rb") as src, open(part, "ab") as out:
            src.seek(offset)
            shutil.copyfileobj(src, out, CHUNK)
        return
    request = urllib.request.Request(url, headers={"User-Agent": "omni-from-scratch"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        mode = "ab" if offset and response.status == 206 else "wb"
        with open(part, mode) as out:
            shutil.copyfileobj(response, out, CHUNK)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()
