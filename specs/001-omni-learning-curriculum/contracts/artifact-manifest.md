# Contract: Boundary Artifact Manifest

`artifacts/manifest.toml` lists every downloadable checkpoint, tokenizer, codec, and processed
dataset (FR-004, SC-010). `omni fetch <id>` reads it, downloads the files, verifies SHA-256, and
places them under `~/.cache/omni/<id>/` (or `--dest`).

```toml
[[artifact]]
id = "ch05/base-tiny"
kind = "checkpoint"                 # checkpoint | dataset | tokenizer | codec
produced_by = "ch05"
description = "Tiny GPT pretrained in Chapter 05 (full.toml), start point for ch06/ch11"
config_sha = "<sha256 of resolved config>"
data_version = "fineweb-edu-sample@<revision>"
license = "Apache-2.0"              # project weights license; data licenses in dataset cards
urls = ["hf://<project-org>/omni-ch05-base-tiny", "<mirror-url>"]
files = [
  { name = "model.safetensors", sha256 = "<...>", bytes = 0 },
  { name = "config.resolved.toml", sha256 = "<...>", bytes = 0 },
  { name = "tokenizer.json", sha256 = "<...>", bytes = 0 },
]
```

## Rules

- Publish with `tools/publish_artifact.py <id> <folder> --url <url> [--data-version V] --verify`:
  it hashes the files, fills this entry (`status = "published"`), and downloads it back to check.
  The optimizer state (`state.safetensors`) is left out unless `--with-optimizer-state`; keep it for
  checkpoints that must resume exactly, such as speedrun stages.

- Weights are stored as `safetensors` only (no pickle), for safety and portability.
- Every chapter's `boundary_in` ids MUST exist here. CI fails otherwise.
- Speedrun stage outputs use ids `speedrun/<tier>/S<k>` so any stage can resume from a published
  checkpoint.
- A checksum mismatch → exit code 1, with a retry/mirror hint. A partial download resumes.
- Artifact licenses MUST be compatible with the licenses of the data and reused components used
  to produce them (checked by maintainers at publish time).
