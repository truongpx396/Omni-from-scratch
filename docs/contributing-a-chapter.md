# Contributing a chapter, step by step

This walkthrough adds a small bonus-sized topic as a chapter of its own, from an empty template to
a pull request that passes every check. The rules behind each step are in
[the contributor guide](https://github.com/truongpx396/Omni-from-scratch/blob/main/CONTRIBUTING.md).
As an example, we add a short topic on label smoothing.

## 1. Create the chapter from the template

```bash
uv run python tools/new_chapter.py ch98 label_smoothing --title "Label smoothing"
```

This copies `templates/chapter/` to `chapters/ch98_label_smoothing/`, fills in the id, title and
part, and renders the generated files. Run the checker now:

```bash
uv run python tools/check_chapters.py ch98
```

It fails, and says why: every `TODO(fill)` marker is "unfilled template content". If you delete a
part, such as `exercises/`, it names the missing file instead:
`ch98: [a] missing exercises/exercises.py`.

## 2. Write the chapter in `main.py`

`main.py` is the only file you edit by hand. It holds prose cells (`# %% [markdown]`) and code
cells (`# %%`). Keep the template's sections: "In one sentence", the analogy, "What you will
build", "At a glance", the numbered sections, the pitfalls table, the scale-up path, the recap,
the exercises and further reading.

Put library code in a cell tagged for export:

```python
# %% tags=["export=omni/train/label_smoothing.py"]
import torch.nn.functional as F


def smoothed_loss(logits, targets, eps=0.1):
    """Cross-entropy against targets mixed with a uniform distribution."""
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), label_smoothing=eps)
```

List the module in `chapter.toml`'s `exports`. A chapter imports only from earlier chapters.

## 3. Regenerate and check, often

```bash
uv run python tools/build_chapters.py      # notebook, README, summary.py, omni/ modules
uv run python tools/check_chapters.py ch98  # anatomy, ownership, readability, licenses
```

After you add or change a diagram, run `uv run python tools/build_chapters.py --render-diagrams`
once and commit the new `diagrams/*.svg`: notebooks show these pictures, because Colab and Kaggle
do not draw Mermaid. Keep the notebook working there too: find files with `REPO_ROOT` (from
`omni.core.paths`), not `__file__`, and build tensors on the model's device (`DEVICE`, from
`omni.core.device`). In `chapter.toml`, `compute.notebook` says which runtime the notebook needs.

Do not write times into "At a glance": give its table a `| **Tracks** |` row, and the build puts
three rows above it from `chapter.toml`. **Your time** comes from `study_hours` (reading, running
the cells and the exercises) and `reading_minutes`. **Runs on** comes from `compute.notebook` and
`compute.smoke`. **Full run** comes from `compute.full`, on `laptop-cpu` or `rtx4090-24gb`; the
L4, A10G and free T4 times are scaled from it with the speeds in `omni/core/estimate.py`. Add
`compute.smoke.note` or `compute.full_note` for anything else, and a `[compute.t4]` table (`text`
and `short`) when the T4 estimate does not apply. `gives` is the chapter's row in the roadmap.

The readability rules are strict on purpose: short sentences, terms defined on first use, a prose
cell before every code cell, cells of at most 40 lines.

## 4. Tests, exercises and expected outputs

- `tests/test_reference.py`: compare `smoothed_loss` with a hand calculation on a tiny example.
- `tests/test_overfit.py`: a tiny model still memorizes a tiny batch with smoothing on.
- `tests/test_smoke.py`: `main.py`, `summary.py --config configs/smoke.toml` and the solutions
  run on a CPU in minutes.
- `exercises/exercises.py` and `solutions/solutions.py`: three exercises with checks.
- `expected/outputs.md`: what the smoke run printed, with hardware and date; `expected/PENDING`
  for a full run you could not do, with an owner.

```bash
uv run pytest chapters/ch98_label_smoothing
```

## 5. Docs, changelog, pull request

Add the chapter to `zensical.toml`'s `nav`, add a `CHANGELOG.md` entry, and open a pull request.
The template's checklist is the Definition of Done; continuous integration (CI) runs the same
checks on Linux, macOS and Windows.
