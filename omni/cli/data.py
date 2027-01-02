"""`omni data <recipe> --config FILE`: download and prepare training data.

Recipes:
- `fineweb-sample`: download FineWeb-Edu (sample-10BT) Parquet shards one at a time and write their
  text to `data.path`, until `data.max_bytes` bytes. Documents are separated by `<|eos|>` lines,
  the same format as the bundled sample. The pretrain stage tokenizes this file into shards.
  Needs the `data` dependency group: `uv sync --group data`.
- `clean` (Chapter 07): filter, deduplicate and decontaminate the documents in `data.path`. Writes
  `<name>.clean.txt` (same format) and `<name>.clean.report.json` next to it.

Both recipes can be stopped and run again. `fineweb-sample` writes `<file>.done.json` when it
finishes and skips the work next time (downloaded shards are cached by the Hugging Face hub).
`clean` saves each finished step in `<name>.clean.work/` and continues from the last one; the
folder is removed when the recipe finishes.
"""

import json
from pathlib import Path

from omni.core.config import load_config
from omni.core.errors import ConfigError

REPO = "HuggingFaceFW/fineweb-edu"
SHARD = "sample/10BT/{index:03d}_00000.parquet"
N_SHARDS = 14
SEPARATOR = "\n<|eos|>\n"


def add_arguments(parser) -> None:
    """Register `omni data` arguments."""
    parser.add_argument(
        "recipe", choices=["fineweb-sample", "clean"], help="which data recipe to run"
    )
    parser.add_argument("--config", required=True, help="a TOML config with data.path")
    parser.add_argument("overrides", nargs="*", help="section.key=value overrides")


def write_text_from_parquet(parquet_path, out, budget: int) -> tuple[int, bool]:
    """Append documents from a Parquet file's `text` column to `out`.

    Returns (bytes written, full): full is True when the next document did not fit the budget.
    """
    import pyarrow.parquet as pq

    written = 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(columns=["text"], batch_size=1000):
        for text in batch.column("text").to_pylist():
            chunk = (text.strip() + SEPARATOR).encode("utf-8")
            if written + len(chunk) > budget:
                return written, True
            out.write(chunk)
            written += len(chunk)
    return written, False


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
            added, full = write_text_from_parquet(path, out, max_bytes - total)
            total += added
            print(f"shard {index}: +{added / 1e6:,.0f} MB (total {total / 1e6:,.0f} MB)")
            if full or added == 0:  # full: stop here, not after downloading one more shard
                break
    return total


def clean_file(path: Path) -> tuple[Path, dict]:
    """Clean the documents of a `<|eos|>`-separated text file; return the output path and report."""
    import shutil

    from omni.data.pipeline.clean import clean_documents
    from omni.data.pipeline.download import iter_text_documents

    if not path.exists():
        raise ConfigError(f"no such data file: {path}")
    work = path.with_name(path.stem + ".clean.work")
    if work.exists():
        print(f"continuing from the finished steps in {work}")
    kept, report = clean_documents(list(iter_text_documents(path)), work_dir=work)
    out = path.with_name(path.stem + ".clean.txt")
    out.write_text(SEPARATOR.join(kept) + SEPARATOR, encoding="utf-8")
    report_path = path.with_name(path.stem + ".clean.report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(work)  # finished: the step results are no longer needed
    return out, report


def run(args) -> int:
    """Run the chosen recipe."""
    cfg = load_config(args.config, args.overrides)
    if args.recipe == "clean":
        if not cfg.data.path:
            raise ConfigError("set data.path (the text file to clean)")
        out, report = clean_file(cfg.resolve(cfg.data.path))
        print(f"kept {report['documents_out']} of {report['documents_in']} documents -> {out}")
        return 0
    if not cfg.data.path or not cfg.data.max_bytes:
        raise ConfigError("set data.path (output file) and data.max_bytes (how much text)")
    out = cfg.resolve(cfg.data.path)
    done = out.with_name(out.name + ".done.json")
    if (
        done.exists()
        and json.loads(done.read_text(encoding="utf-8"))["max_bytes"] == cfg.data.max_bytes
    ):
        print(f"already downloaded: {out} (delete {done.name} to download again)")
        return 0
    total = fineweb_sample(out, cfg.data.max_bytes)
    done.write_text(json.dumps({"max_bytes": cfg.data.max_bytes, "bytes": total}), encoding="utf-8")
    print(f"wrote {total:,} bytes to {out}")
    return 0
