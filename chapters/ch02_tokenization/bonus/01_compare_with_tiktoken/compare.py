"""Compare our BPE tokenizer with tiktoken's cl100k_base on the bundled sample."""

import time
from pathlib import Path

import tiktoken

from omni.tokenizers.bpe import BPETokenizer

ROOT = Path(__file__).resolve().parents[4]
text = (ROOT / "data/samples/text/fineweb_edu_sample.txt").read_text(encoding="utf-8")
train, test = text[:1_000_000], text[-200_000:]
ours = BPETokenizer.train(train, vocab_size=4096)
theirs = tiktoken.get_encoding("cl100k_base")
n_bytes = len(test.encode("utf-8"))
for name, encode in [("ours (4k)", ours.encode), ("tiktoken cl100k", theirs.encode)]:
    start = time.perf_counter()
    n_tokens = len(encode(test))
    seconds = time.perf_counter() - start
    print(f"{name:16s} {n_bytes / n_tokens:.2f} bytes/token  {seconds * 1000:.0f} ms")
