"""Shared fixtures for the Appendix A tests."""

import os
import runpy
from pathlib import Path

import pytest

CHAPTER_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def chapter():
    """Every name defined by running main.py top to bottom, from the chapter folder."""
    old_cwd = os.getcwd()
    os.chdir(CHAPTER_DIR)  # like a notebook: relative paths such as configs/smoke.toml work
    try:
        return runpy.run_path(str(CHAPTER_DIR / "main.py"))
    finally:
        os.chdir(old_cwd)
