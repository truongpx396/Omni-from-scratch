"""Tests for tools/new_chapter.py: the Phase 2 checkpoint (task T033)."""

import shutil
from pathlib import Path

import check_chapters
import new_chapter
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_new_chapter_fails_only_on_unfilled_content(repo):
    shutil.copytree(ROOT / "templates", repo / "templates")
    dest = new_chapter.create("ch00", "setup", "Setup", root=repo)
    assert (dest / "main.ipynb").exists() and (dest / "summary.py").exists()
    found = [p for p in check_chapters.run_checks(repo, ["ch00"])]
    assert found, "a fresh chapter must not pass: it still has TODO(fill) markers"
    assert all("[m] unfilled template content" in p for p in found), found


def test_placeholders_are_filled(repo):
    dest = new_chapter.create("ch07", "data", "Data at scale", root=repo)
    toml = (dest / "chapter.toml").read_text(encoding="utf-8")
    assert 'id = "ch07"' in toml and "order = 7" in toml and 'part = "I"' in toml
    assert "{{" not in (dest / "main.py").read_text(encoding="utf-8")


def test_refuses_bad_ids_and_existing_folders(repo):
    with pytest.raises(SystemExit):
        new_chapter.create("chapter7", "data", root=repo)
    with pytest.raises(SystemExit):
        new_chapter.create("ch99", "demo", root=repo)  # chapters/ch99_demo already exists
