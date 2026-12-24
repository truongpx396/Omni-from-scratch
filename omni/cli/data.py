"""`omni data <recipe> --config FILE`: download and prepare training data.

Recipes:
- `fineweb-sample`: download FineWeb-Edu (sample-10BT) Parquet shards one at a time and write their
  text to `data.path`, until `data.max_bytes` bytes. Documents are separated by `<|eos|>` lines,
  the same format as the bundled sample. The pretrain stage tokenizes this file into shards.

Needs the `data` dependency group: `uv sync --group data`. Chapter 07 adds filtering, deduplication
and mixing recipes.
"""

from pathlib import Path

from omni.core.config import load_config
from omni.core.errors import ConfigError

REPO = "HuggingFaceFW/fineweb-edu"
SHARD = "sample/10BT/{index:03d}_00000.parquet"
N_SHARDS = 14
SEPARATOR = "\n<|eos|>\n"


def add_arguments(parser) -> None:
    """Register `omni data` arguments."""
    parser.add_argument("recipe", choices=["fineweb-sample"], help="which data recipe to run")
    parser.add_argument("--config", required=True, help="a TOML config with data.path")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")


def write_text_from_parquet(parquet_path, out, budget: int) -> int:
    """Append documents from a Parquet file's `text` column to `out`; return bytes written."""
    import pyarrow.parquet as pq

    written = 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(columns=["text"], batch_size=1000):
        for text in batch.column("text").to_pylist():
            chunk = (text.strip() + SEPARATOR).encode("utf-8")
            if written + len(chunk) > budget:
                return written
            out.write(chunk)
            written += len(chunk)
    return written


def fineweb_sample(out_path: Path, max_bytes: int) -> int:
    """Download shards until max_bytes of text are written to out_path."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ConfigError("this recipe needs the data group: uv sync --group data") from None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(out_path, "wb") as out:
        for index in range(N_SHARDS):
            if total >= max_bytes:
                break
            path = hf_hub_download(REPO, SHARD.format(index=index), repo_type="dataset")
            added = write_text_from_parquet(path, out, max_bytes - total)
            total += added
            print(f"shard {index}: +{added / 1e6:,.0f} MB (total {total / 1e6:,.0f} MB)")
            if added == 0:
                break
    return total


def run(args) -> int:
    """Run the chosen recipe."""
    cfg = load_config(args.config, args.overrides)
    if not cfg.data.path or not cfg.data.max_bytes:
        raise ConfigError("set data.path (output file) and data.max_bytes (how much text)")
    out = cfg.resolve(cfg.data.path)
    total = fineweb_sample(out, cfg.data.max_bytes)
    print(f"wrote {total:,} bytes to {out}")
    return 0
