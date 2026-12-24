"""Shared test setup."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Fixture chapters contain their own tests; they are run by the tooling tests, not collected here.
collect_ignore_glob = ["fixtures/*"]

# Maintainer tools live in tools/ (not a package); make them importable for the tool tests.
sys.path.insert(0, str(ROOT / "tools"))
