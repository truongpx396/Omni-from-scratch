"""Fixtures for the tooling tests: a small throwaway repository with one valid chapter."""

import shutil
from pathlib import Path

import build_chapters
import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def add_chapter(
    root: Path, folder: str, chapter_id: str | None = None, order: int | None = None
) -> Path:
    """Copy the ch99_demo fixture into root/chapters/<folder>, optionally renaming its id."""
    dest = root / "chapters" / folder
    shutil.copytree(FIXTURES / "chapters" / "ch99_demo", dest)
    if chapter_id:
        toml = dest / "chapter.toml"
        text = toml.read_text(encoding="utf-8").replace('id = "ch99"', f'id = "{chapter_id}"')
        text = text.replace("order = 99", f"order = {order}")
        toml.write_text(text, encoding="utf-8")
    return dest


@pytest.fixture
def repo(tmp_path) -> Path:
    """A temporary repo: skeleton files + chapters/ch99_demo, with generated files rendered."""
    root = tmp_path / "repo"
    shutil.copytree(FIXTURES / "repo_skeleton", root)
    add_chapter(root, "ch99_demo")
    build_chapters.write(build_chapters.render_all(root), root)
    return root


@pytest.fixture(name="add_chapter")
def add_chapter_fixture():
    """Give tests the add_chapter helper (conftest modules cannot be imported directly)."""
    return add_chapter
