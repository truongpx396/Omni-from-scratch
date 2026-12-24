"""Shared fixtures for the Chapter 03 tests.

`attn` is the library module `omni.nn.attention`. Until `tools/build_chapters.py` exists, it is
built in memory from the cells tagged `export=omni/nn/attention.py` in `main.py`, which is exactly
what the generator will write to disk. `chapter` holds every name defined in `main.py`.
"""

import json
import os
import re
import runpy
import types
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]
MAIN = CHAPTER_DIR / "main.py"
EXPORT_TAG = "export=omni/nn/attention.py"


def export_cells_source(path: Path, tag: str) -> str:
    """Concatenate the code of every percent-format cell carrying `tag`, in order."""
    cells, current, keep = [], [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            if keep:
                cells.append("\n".join(current))
            current, keep = [], False
            match = re.search(r"tags=(\[.*?\])", line)
            keep = bool(match) and tag in json.loads(match.group(1))
            continue
        current.append(line)
    if keep:
        cells.append("\n".join(current))
    return "\n\n".join(cells)


@pytest.fixture(scope="session")
def attn():
    """The `omni.nn.attention` library module (generated file, or built in memory)."""
    try:
        from omni.nn import attention  # available once tools/build_chapters.py has run
        return attention
    except ImportError:
        module = types.ModuleType("omni.nn.attention")
        exec(compile(export_cells_source(MAIN, EXPORT_TAG), str(MAIN), "exec"), module.__dict__)
        return module


@pytest.fixture(scope="session")
def chapter():
    """Every name defined by running the chapter source top to bottom, from its own folder."""
    old_cwd = os.getcwd()
    os.chdir(CHAPTER_DIR)  # like a notebook: relative paths such as configs/smoke.toml work
    try:
        return runpy.run_path(str(MAIN))
    finally:
        os.chdir(old_cwd)
