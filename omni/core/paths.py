"""Where the repository is on disk.

Notebooks (Google Colab, Kaggle, Jupyter) do not define `__file__`, so chapter and exercise code
that runs in a notebook cannot use `Path(__file__)` to find data. It imports REPO_ROOT instead:

    from omni.core.paths import REPO_ROOT
    sample = REPO_ROOT / "data" / "samples" / "text" / "fineweb_edu_sample.txt"
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
