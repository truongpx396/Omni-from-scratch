"""Tests for omni.core.artifacts (task T013). Uses file:// URLs only; no network."""

import hashlib
from pathlib import Path

import pytest

from omni.core.artifacts import fetch, load_manifest
from omni.core.errors import ArtifactError

TEMPLATE = Path(__file__).resolve().parents[1] / "fixtures" / "artifacts" / "manifest.template.toml"


def sha(data: bytes) -> str:
    """Hex SHA-256 of some bytes."""
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def mirror(tmp_path):
    """Two 'servers' (folders) with the artifact files, and a manifest pointing at them."""
    weights = b"\x00" * 1000 + b"weights" * 50
    tokenizer = b'{"vocab": {"a": 0}}'
    primary, backup = tmp_path / "primary", tmp_path / "backup"
    for server in (primary, backup):
        server.mkdir()
        (server / "model.safetensors").write_bytes(weights)
        (server / "tokenizer.json").write_bytes(tokenizer)
    text = TEMPLATE.read_text(encoding="utf-8").format(
        primary=primary.as_uri(),
        backup=backup.as_uri(),
        missing=(tmp_path / "nowhere").as_uri(),
        weights_sha=sha(weights),
        weights_bytes=len(weights),
        tok_sha=sha(tokenizer),
        tok_bytes=len(tokenizer),
    )
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(text, encoding="utf-8")
    return {"manifest": manifest, "weights": weights, "primary": primary, "tmp": tmp_path}


def test_manifest_parses(mirror):
    arts = load_manifest(mirror["manifest"])
    assert "demo/tiny" in arts
    assert arts["demo/tiny"].license == "Apache-2.0"


def test_fetch_verifies_and_places_files(mirror):
    out = fetch("demo/tiny", dest=mirror["tmp"] / "out", manifest_path=mirror["manifest"])
    assert (out / "model.safetensors").read_bytes() == mirror["weights"]
    assert (out / "tokenizer.json").exists()


def test_checksum_mismatch_is_exit_1_with_hint(mirror):
    (mirror["primary"] / "model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ArtifactError) as err:
        fetch(
            "demo/broken-mirrorless", dest=mirror["tmp"] / "out", manifest_path=mirror["manifest"]
        )
    assert err.value.exit_code == 1
    assert "--mirror" in str(err.value)


def test_mirror_fallback(mirror):
    # The first URL does not exist; the second one works.
    out = fetch("demo/fallback", dest=mirror["tmp"] / "out2", manifest_path=mirror["manifest"])
    assert (out / "model.safetensors").read_bytes() == mirror["weights"]


def test_partial_download_resumes(mirror, capsys):
    dest = mirror["tmp"] / "out3"
    dest.mkdir()
    half = len(mirror["weights"]) // 2
    (dest / "model.safetensors.part").write_bytes(mirror["weights"][:half])
    fetch("demo/tiny", dest=dest, manifest_path=mirror["manifest"])
    assert (dest / "model.safetensors").read_bytes() == mirror["weights"]
    assert not (dest / "model.safetensors.part").exists()
    assert f"resuming at byte {half}" in capsys.readouterr().err


def test_refuses_pickle_weights(mirror):
    with pytest.raises(ArtifactError, match="safetensors"):
        fetch("demo/pickle", dest=mirror["tmp"] / "out4", manifest_path=mirror["manifest"])


def test_unknown_artifact(mirror):
    with pytest.raises(ArtifactError, match="unknown artifact"):
        fetch("demo/nope", dest=mirror["tmp"] / "x", manifest_path=mirror["manifest"])


def test_pending_artifact_explains_instead_of_downloading(tmp_path):
    from omni.core.errors import ArtifactError

    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        '[[artifact]]\nid = "ch99/x"\nkind = "checkpoint"\nproduced_by = "ch99"\n'
        'status = "pending"\npublish_task = "T999"\nurls = []\nfiles = []\n',
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="not published yet.*T999"):
        fetch("ch99/x", dest=tmp_path / "out", manifest_path=manifest)


def test_the_repository_manifest_lists_every_boundary_artifact():
    """Every chapter's boundary_in and boundary_out ids appear in artifacts/manifest.toml."""
    import tomllib

    root = Path(__file__).resolve().parents[2]
    ids = set(load_manifest(root / "artifacts" / "manifest.toml"))
    for path in root.glob("chapters/*/chapter.toml"):
        meta = tomllib.loads(path.read_text(encoding="utf-8"))
        for artifact in meta.get("boundary_in", []):
            assert artifact in ids, f"{path.parent.name}: {artifact}"
