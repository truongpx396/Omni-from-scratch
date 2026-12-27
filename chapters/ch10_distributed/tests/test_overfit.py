"""Overfit test: `omni train --simulate 2` (data parallel) memorizes a tiny repeated text."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

CONFIG = """
[run]
name = "overfit"
seed = 0
out_dir = "{out}"
[data]
path = "{text}"
seq_len = 32
val_fraction = 0.1
[model]
arch = "gpt_modern"
vocab_size = 300
d_model = 64
n_layers = 2
n_heads = 4
pos = "rope"
[train]
max_steps = 150
batch_size = 8
[optim]
lr = 0.005
warmup_steps = 10
[parallel]
strategy = "ddp"
[eval]
every_steps = 150
iters = 1
[log]
every_steps = 50
"""


def test_two_simulated_ranks_memorize_a_short_text(tmp_path):
    text = tmp_path / "text.txt"
    text.write_text("the cat sat on the mat and the dog ran to the sun. " * 200, encoding="utf-8")
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(out=tmp_path.as_posix(), text=text.as_posix()),
                      encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "omni.cli.main", "train", "pretrain",
                             "--config", str(config), "--simulate", "2"], capture_output=True,
                            text=True, encoding="utf-8", cwd=ROOT, timeout=600,
                            env={**os.environ, "PYTHONUTF8": "1"})
    assert result.returncode == 0, result.stderr[-3000:]
    losses = [float(x) for x in re.search(r"final loss by rank: \[(.*)\]", result.stdout)
              .group(1).split(",")]
    assert len(losses) == 2 and max(losses) < 0.5, result.stdout[-1000:]
