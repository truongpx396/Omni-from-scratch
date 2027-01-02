"""Tests for `omni chat` and `omni data` (offline: a tiny checkpoint and a fake Parquet file)."""

import io

import pytest
import torch

from omni.cli import main as cli
from omni.core.checkpoint import save_checkpoint
from omni.core.config import load_config


@pytest.fixture
def checkpoint(tmp_path):
    """A tiny trained-from-nothing checkpoint folder, laid out like the pretrain stage's."""
    from omni.nn.gpt import GPT, GPTConfig
    from omni.tokenizers.bpe import SPECIAL_TOKENS, BPETokenizer

    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text(
        "[run]\nseed = 0\n[data]\nseq_len = 16\n[model]\nvocab_size = 300\nd_model = 32\n"
        "n_layers = 1\nn_heads = 4\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    tok = BPETokenizer.train("the cat sat on the mat " * 20, 300)
    assert tok.vocab_size <= 300 and len(SPECIAL_TOKENS) == 8  # tiny text: fewer merges
    cfg.model.vocab_size = tok.vocab_size  # as the pretrain stage does
    torch.manual_seed(0)
    ckpt = tmp_path / "ckpt"
    save_checkpoint(ckpt, GPT(GPTConfig.from_config(cfg)), config=cfg)
    tok.save(ckpt / "tokenizer.json")
    return ckpt


def test_chat_one_prompt(checkpoint, capsys):
    code = cli.main(
        [
            "chat",
            "--ckpt",
            str(checkpoint),
            "--prompt",
            "the cat",
            "--max-tokens",
            "5",
            "--seed",
            "0",
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.startswith("the cat")


def test_chat_interactive_until_empty_line(checkpoint, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("the\n\n"))
    assert cli.main(["chat", "--ckpt", str(checkpoint), "--max-tokens", "3"]) == 0


def test_chat_rejects_a_folder_that_is_not_a_checkpoint(tmp_path, capsys):
    assert cli.main(["chat", "--ckpt", str(tmp_path)]) == 2
    assert "model.safetensors" in capsys.readouterr().err


def test_parquet_text_respects_the_byte_budget(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from omni.cli.data import SEPARATOR, write_text_from_parquet

    docs = [f"document number {i}" for i in range(100)]
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"text": docs, "id": list(range(100))}), path)
    out_path = tmp_path / "out.txt"
    with open(out_path, "wb") as out:
        written, full = write_text_from_parquet(path, out, budget=200)
    text = out_path.read_text(encoding="utf-8")
    assert written == len(text.encode("utf-8")) <= 200
    assert full  # the budget, not the end of the file, stopped it
    assert text.startswith("document number 0" + SEPARATOR)
    assert text.endswith(SEPARATOR)  # never cuts a document in half


def test_download_stops_when_the_budget_is_full(tmp_path, monkeypatch):
    """A full budget ends the download: no extra shard for a few missing bytes."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import sys
    import types

    from omni.cli import data

    path = tmp_path / "shard.parquet"
    pq.write_table(pa.table({"text": [f"document number {i}" for i in range(100)]}), path)
    fetched = []

    def fake_download(repo, filename, repo_type):
        fetched.append(filename)
        return str(path)

    hub = types.SimpleNamespace(hf_hub_download=fake_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    total = data.fineweb_sample(tmp_path / "out" / "text.txt", max_bytes=250)
    assert fetched == [data.SHARD.format(index=0)]  # stops short of 250, yet fetches one shard
    assert 0 < total <= 250


def test_clean_recipe_writes_clean_text_and_a_report(tmp_path, capsys):
    """`omni data clean` drops a fragment and an exact copy, and reports both."""
    pytest.importorskip("numpy")
    good = "The river carries soil from the hills down to the wide valley floor below. " * 8
    other = "Plants turn light, water and air into sugar, and they release oxygen as well. " * 8
    text = "\n<|eos|>\n".join([good, other, good, "Page 3 of 7"]) + "\n<|eos|>\n"
    (tmp_path / "docs.txt").write_text(text, encoding="utf-8")
    cfg = tmp_path / "c.toml"
    cfg.write_text('[run]\nseed = 0\n[data]\npath = "docs.txt"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")  # marks the root for resolve()
    assert cli.main(["data", "clean", "--config", str(cfg)]) == 0
    assert "kept 2 of 4 documents" in capsys.readouterr().out
    report = (tmp_path / "docs.clean.report.json").read_text(encoding="utf-8")
    assert '"exact_duplicates": 1' in report and '"filter:min_words": 1' in report
    assert (tmp_path / "docs.clean.txt").read_text(encoding="utf-8").count("<|eos|>") == 2


def test_clean_recipe_continues_after_a_stop(tmp_path, capsys, monkeypatch):
    """A clean that dies in near-dedup keeps its filter step; the rerun skips the filters."""
    from omni.data.pipeline import clean

    good = "The river carries soil from the hills down to the wide valley floor below. " * 8
    other = "Plants turn light, water and air into sugar, and they release oxygen as well. " * 8
    text = "\n<|eos|>\n".join([good, other, good, "Page 3 of 7"]) + "\n<|eos|>\n"
    (tmp_path / "docs.txt").write_text(text, encoding="utf-8")
    cfg = tmp_path / "c.toml"
    cfg.write_text('[run]\nseed = 0\n[data]\npath = "docs.txt"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")

    def crash(*args, **kwargs):
        """Simulate a job killed during near-duplicate search."""
        raise KeyboardInterrupt

    monkeypatch.setattr(clean, "near_step", crash)
    assert cli.main(["data", "clean", "--config", str(cfg)]) != 0  # the job stopped
    work = tmp_path / "docs.clean.work"
    assert (work / "filters.json").exists() and (work / "exact.json").exists()

    monkeypatch.undo()
    monkeypatch.setattr(clean, "filter_step", crash)  # must not run again
    assert cli.main(["data", "clean", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "continuing from the finished steps" in out and "kept 2 of 4 documents" in out
    assert not work.exists()  # removed once the recipe finished
