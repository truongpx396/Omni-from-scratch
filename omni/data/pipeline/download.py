# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

from pathlib import Path


def iter_text_documents(path, separator="<|eos|>"):
    """Yield documents from a text file, where a line holding only `separator` ends a document."""
    lines = []
    with open(Path(path), encoding="utf-8") as f:
        for line in f:
            if line.strip() == separator:
                if lines:
                    yield "".join(lines).strip()
                lines = []
            else:
                lines.append(line)
    if lines:
        yield "".join(lines).strip()


def iter_parquet_documents(paths, column="text", batch_size=1000):
    """Yield documents from the `column` of one or more Parquet files, batch by batch."""
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=[column], batch_size=batch_size):
            yield from batch.column(column).to_pylist()
