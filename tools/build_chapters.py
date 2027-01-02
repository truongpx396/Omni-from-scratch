"""Render every chapter from its single source (research R3, contracts/chapter-anatomy.md).

For each `chapters/*/main.py` and `appendix/*/main.py` (Jupytext percent format) this writes:

| Output | What |
|---|---|
| `main.ipynb` | the notebook, without outputs; diagrams become pictures (see below) |
| `README.md` | the chapter page (markdown + code blocks), also copied to `docs/chapters/` |
| `summary.py` | cells tagged `summary`, then `if __name__ == "__main__": main()` |
| `omni/<path>.py` | cells tagged `export=omni/<path>.py`, in order (the library) |
| `exercises/exercises.ipynb` | the exercises notebook |

Diagrams: notebooks show each ```mermaid block as a picture, because Colab and Kaggle do not
draw Mermaid. The pictures live in `<chapter>/diagrams/<hash>.svg` and are embedded in the
notebook, so viewing it needs no network. After adding or changing a diagram, run
`--render-diagrams` once (it asks mermaid.ink to draw the new ones) and commit the files.

Usage:
    python tools/build_chapters.py              # write everything
    python tools/build_chapters.py ch03         # only chapter 03
    python tools/build_chapters.py --check      # fail (exit 3) if any generated file is stale
    python tools/build_chapters.py --render-diagrams   # draw new diagrams (needs the network)

Every chapter's "At a glance" table gets its time rows (your time, where it runs, the full run),
written from `chapter.toml` by `chapter_time.py`. A full build also writes the tables between the
`<!-- BEGIN GENERATED: ... -->` lines of README.md and docs/roadmap.md.

Every notebook also gets a menu: previous/next links at the top and the bottom, and a folded list
of all chapters. It is built from each `chapter.toml` (id, title, part, order), so adding, renaming
or reordering a chapter changes every notebook: run this tool without chapter ids then.

Never edit generated files: edit `main.py` and run this tool.
"""

import argparse
import base64
import difflib
import hashlib
import re
import sys
import tomllib
import urllib.request
from pathlib import Path
from typing import NamedTuple

import chapter_time
import jupytext
import nbformat

REPO_ROOT = Path(__file__).resolve().parents[1]
README_HEADER = "<!-- GENERATED from main.py: edit main.py, not this file -->\n"
EXPORT_PREFIX = "export="
KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}
REPO_SLUG = "truongpx396/Omni-from-scratch"
GITHUB_URL = f"https://github.com/{REPO_SLUG}"

# The names of the curriculum's parts, as in docs/roadmap.md, in the order the menu lists them.
PART_TITLES = {
    "0": "Part 0: Start",
    "I": "Part I: Language backbone",
    "II": "Part II: Assistant",
    "III": "Part III: Perception",
    "IV": "Part IV: Generation",
    "V": "Part V: Omni",
    "appendix": "Appendices",
}

# Google Colab and Kaggle show a ```mermaid block as raw code, not as a diagram. In notebooks the
# block becomes a picture (an SVG drawn once by mermaid.ink, stored in the chapter's diagrams/
# folder and embedded); GitHub and the docs site draw the README's blocks themselves.
MERMAID_BLOCK = re.compile(r"```mermaid\n(.*?)\n```", re.S)
MERMAID_LABEL = re.compile(r"\[([^\]]+)\]")
MERMAID_INK = "https://mermaid.ink/svg/"

# The first code cell of every generated notebook. It makes a notebook opened straight from GitHub
# in Google Colab or Kaggle work: it fetches the repository, installs the few small packages those
# services lack (they already have PyTorch and NumPy), and moves into the chapter's folder, so
# relative paths such as configs/smoke.toml work. It says whether this notebook needs a GPU (from
# compute.notebook in chapter.toml), so free GPU hours go only to chapters that use them. With
# KEEP_RUNS_ON_DRIVE, the repository's runs/ folder lives in Google Drive, so checkpoints survive
# the session and `--resume auto` continues from them. On a learner's own machine it does nothing.
CLOUD_CELL = """\
# Running on Google Colab or Kaggle? This cell fetches the course and moves into this chapter's
# folder. On your own computer it does nothing. (Kaggle: turn on Internet in the settings panel.)
KEEP_RUNS_ON_DRIVE = False  # Colab: True keeps runs/ (checkpoints) in Google Drive across sessions
import os
import shutil
import subprocess
import sys

ON_CLOUD = "google.colab" in sys.modules or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
NEEDS_GPU = {needs_gpu}  # this notebook trains models; a CPU runtime is enough otherwise
if ON_CLOUD and not os.path.exists("chapter.toml"):
    repo = os.path.abspath("Omni-from-scratch")
    if not os.path.isdir(repo):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "{url}", repo], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "safetensors", "tomli-w",
                    "jsonschema"], check=True)
    sys.path.insert(0, repo)
    os.chdir(os.path.join(repo, "{rel}"))
    import torch

    print("PyTorch", torch.__version__, "| GPU:",
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    if NEEDS_GPU and not torch.cuda.is_available():
        print("This notebook trains models, much faster on a GPU. Colab: Runtime > Change runtime"
              " type > T4 GPU. Kaggle: Settings > Accelerator > GPU T4 x2.")
    if not NEEDS_GPU and torch.cuda.is_available():
        print("This notebook runs well on a CPU. To save your free GPU hours, switch to a CPU"
              " runtime (Colab: Runtime > Change runtime type > CPU. Kaggle: Settings >"
              " Accelerator > None).")
    if sys.version_info < (3, 11) or tuple(map(int, torch.__version__.split(".")[:2])) < (2, 4):
        print("This course needs Python 3.11+ and PyTorch 2.4+: run  pip install -U torch")
if ON_CLOUD and KEEP_RUNS_ON_DRIVE and "google.colab" in sys.modules:
    from google.colab import drive

    drive.mount("/content/drive")  # Google asks you to allow access
    keep, runs = "/content/drive/MyDrive/omni-runs", os.path.abspath("../../runs")
    os.makedirs(keep, exist_ok=True)
    if not os.path.islink(runs):
        if os.path.isdir(runs):  # runs made before Drive was connected: move them there
            shutil.copytree(runs, keep, dirs_exist_ok=True)
            shutil.rmtree(runs)
        os.symlink(keep, runs)
    print("runs/ is kept in Google Drive (MyDrive/omni-runs); continue a run with --resume auto")"""


def chapter_id(folder: Path) -> str:
    """ch03_attention -> ch03; appendix/A_pytorch_primer -> appA."""
    prefix = folder.name.split("_")[0]
    return f"app{prefix}" if folder.parent.name == "appendix" else prefix


def find_chapters(root: Path, ids: list[str] | None = None) -> list[Path]:
    """Chapter and appendix folders that have a main.py, optionally filtered by id."""
    found = sorted(
        p.parent for p in [*root.glob("chapters/*/main.py"), *root.glob("appendix/*/main.py")]
    )
    if ids:
        found = [d for d in found if chapter_id(d) in ids or d.name in ids]
    return found


def read_cells(source: Path) -> list[dict]:
    """Read a percent-format file into simple cell dicts: kind, source, tags."""
    nb = jupytext.read(source, fmt="py:percent")
    cells = []
    for cell in nb.cells:
        tags = list(cell.get("metadata", {}).get("tags", []))
        cells.append({"kind": cell.cell_type, "source": cell.source, "tags": tags})
    return cells


def cloud_cell(rel: str, needs_gpu: bool = False) -> str:
    """The cloud setup cell for the chapter folder `rel` (repository-relative, POSIX)."""
    cell = CLOUD_CELL.replace("{url}", GITHUB_URL + ".git").replace("{rel}", rel)
    return cell.replace("{needs_gpu}", str(needs_gpu))


def read_meta(chapter: Path) -> dict:
    """The chapter's chapter.toml, or {} if it has none."""
    path = chapter / "chapter.toml"
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def needs_gpu(chapter: Path) -> bool:
    """compute.notebook in chapter.toml: "gpu" for notebooks that train models for minutes."""
    meta = chapter / "chapter.toml"
    if not meta.exists():
        return False
    with open(meta, "rb") as f:
        return tomllib.load(f).get("compute", {}).get("notebook") == "gpu"


def diagram_file(diagrams: Path, code: str) -> Path:
    """Where the picture of one diagram is stored: named by a hash of its Mermaid code."""
    return diagrams / f"{hashlib.sha256(code.encode()).hexdigest()[:12]}.svg"


def mermaid_as_picture(markdown: str, diagrams: Path | None = None) -> str:
    """Replace each ```mermaid block with a picture of it; the alt text lists the boxes.

    The stored SVG is embedded when it exists; otherwise the picture is a mermaid.ink link.
    """

    def picture(m: re.Match) -> str:
        code = m.group(1)
        labels = list(dict.fromkeys(MERMAID_LABEL.findall(code)))
        alt = "Diagram: " + ", ".join(labels) if labels else "Diagram"
        svg = diagram_file(diagrams, code) if diagrams is not None else None
        if svg is not None and svg.exists():
            data = base64.b64encode(svg.read_bytes()).decode()
            return f"![{alt}](data:image/svg+xml;base64,{data})"
        return f"![{alt}]({MERMAID_INK}{base64.urlsafe_b64encode(code.encode()).decode()})"

    return MERMAID_BLOCK.sub(picture, markdown)


def diagram_codes(chapter: Path) -> list[str]:
    """The Mermaid code of every diagram in a chapter's main.py."""
    return [
        code
        for cell in read_cells(chapter / "main.py")
        if cell["kind"] == "markdown"
        for code in MERMAID_BLOCK.findall(cell["source"])
    ]


def missing_diagrams(root: Path, ids: list[str] | None = None) -> list[tuple[Path, str]]:
    """(picture file, Mermaid code) for every diagram whose picture is not stored yet."""
    return [
        (diagram_file(chapter / "diagrams", code), code)
        for chapter in find_chapters(root, ids)
        for code in diagram_codes(chapter)
        if not diagram_file(chapter / "diagrams", code).exists()
    ]


def fetch_svg(code: str) -> bytes:
    """Ask mermaid.ink to draw one diagram; refuse anything that is not a plain SVG picture."""
    url = MERMAID_INK + base64.urlsafe_b64encode(code.encode()).decode()
    request = urllib.request.Request(url, headers={"User-Agent": "omni-from-scratch-build"})
    with urllib.request.urlopen(request, timeout=60) as response:
        svg = response.read()
    if not svg.lstrip().startswith(b"<svg") or re.search(rb"<script|\son\w+=", svg, re.I):
        raise SystemExit(f"error: mermaid.ink did not return a plain SVG picture for:\n{code}")
    return svg


def render_diagrams(root: Path, ids: list[str] | None = None, fetch=fetch_svg) -> int:
    """Store a picture for every new diagram; delete pictures no diagram uses any more."""
    missing = missing_diagrams(root, ids)
    for path, code in missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(code))
    for chapter in find_chapters(root, ids):
        used = {diagram_file(chapter / "diagrams", code) for code in diagram_codes(chapter)}
        for old in (chapter / "diagrams").glob("*.svg"):
            if old not in used:
                old.unlink()
    return len(missing)


def notebook_json(
    cells: list[dict],
    rel: str | None = None,
    diagrams: Path | None = None,
    gpu: bool = False,
    menu: tuple[str, str] | None = None,
) -> str:
    """A deterministic notebook: fixed cell ids, minimal metadata, no outputs.

    With `rel`, the cloud setup cell (id `cloud-setup`) follows the first markdown cell. With
    `menu`, its first text goes just above that cell and its second text ends the notebook.
    """
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"kernelspec": KERNEL, "language_info": {"name": "python"}}
    for i, cell in enumerate(cells):
        if menu is not None and i == 1:
            nb.cells.append(nbformat.v4.new_markdown_cell(menu[0], id="chapter-menu"))
        if rel is not None and i == 1:
            nb.cells.append(
                nbformat.v4.new_code_cell(
                    cloud_cell(rel, gpu), id="cloud-setup", metadata={"tags": ["cloud-setup"]}
                )
            )
        meta = {"tags": cell["tags"]} if cell["tags"] else {}
        if cell["kind"] == "markdown":
            source = mermaid_as_picture(cell["source"], diagrams)
            nb.cells.append(nbformat.v4.new_markdown_cell(source, id=f"cell-{i}", metadata=meta))
        else:
            nb.cells.append(
                nbformat.v4.new_code_cell(cell["source"], id=f"cell-{i}", metadata=meta)
            )
    if menu is not None and menu[1]:
        nb.cells.append(nbformat.v4.new_markdown_cell(menu[1], id="chapter-menu-end"))
    return nbformat.writes(nb) + "\n"


def cloud_urls(notebook: str) -> tuple[str, str]:
    """(Colab URL, Kaggle URL) that open the repository notebook `notebook` from main."""
    colab = f"https://colab.research.google.com/github/{REPO_SLUG}/blob/main/{notebook}"
    kaggle = f"https://kaggle.com/kernels/welcome?src={GITHUB_URL}/blob/main/{notebook}"
    return colab, kaggle


class Entry(NamedTuple):
    """One chapter or appendix in the notebook menu."""

    rel: str  # its folder, repository-relative: chapters/ch04_gpt
    label: str  # "Chapter 04" or "Appendix A"
    title: str
    part: str
    order: float
    has_exercises: bool


def read_entries(root: Path) -> list[Entry]:
    """Every chapter that has a notebook and a chapter.toml, in reading order."""
    entries = []
    for chapter in find_chapters(root):
        if not (chapter / "chapter.toml").exists():
            continue
        with open(chapter / "chapter.toml", "rb") as f:
            meta = tomllib.load(f)
        number = chapter.name.split("_")[0]
        appendix = meta["part"] == "appendix"
        entries.append(
            Entry(
                rel=chapter.relative_to(root).as_posix(),
                label=f"Appendix {number}" if appendix else f"Chapter {number[2:]}",
                title=meta["title"],
                part=meta["part"],
                order=meta["order"],
                has_exercises=(chapter / "exercises" / "exercises.py").exists(),
            )
        )
    return sorted(entries, key=lambda e: e.order)


def menu_links(entries: list[Entry], here: Entry, in_exercises: bool) -> str:
    """Previous, exercises (or back to the chapter) and next: one line for Colab, one for Kaggle.

    Appendices are not read in order, so they have no previous and next.
    """
    stops = []  # (text before the link, link text, notebook, text after the link)
    path = [e for e in entries if e.part != "appendix"]
    at = path.index(here) if here in path else None
    if at:
        stops.append(("← ", f"{path[at - 1].label}: {path[at - 1].title}", path[at - 1].rel, ""))
    if in_exercises:
        stops.append(("", f"Back to {here.label}", here.rel, ""))
    elif here.has_exercises:
        stops.append(("", "Exercises", f"{here.rel}/exercises", ""))
    if at is not None and at + 1 < len(path):
        stops.append(("", f"{path[at + 1].label}: {path[at + 1].title}", path[at + 1].rel, " →"))
    lines = []
    for service, name in enumerate(("Colab", "Kaggle")):
        links = [
            f"{before}[{text}]({cloud_urls(notebook_in(folder))[service]}){after}"
            for before, text, folder, after in stops
        ]
        if links:
            lines.append(f"**{name}:** " + " · ".join(links))
    return "\n\n".join(lines)


def notebook_in(folder: str) -> str:
    """The notebook of a chapter folder, or of its exercises folder."""
    return f"{folder}/{'exercises' if folder.endswith('/exercises') else 'main'}.ipynb"


def chapter_list(entries: list[Entry], here: Entry) -> str:
    """A folded list of every chapter, by part. The blank lines let Markdown work inside HTML."""
    lines = [
        "<details>",
        "<summary><b>All chapters</b> (click to open)</summary>",
        "",
        "Each title opens in Colab. Every notebook starts its own session, so run its setup cell"
        " first. To find your checkpoints again in the next Colab notebook, set"
        " `KEEP_RUNS_ON_DRIVE = True` in that cell.",
    ]
    for part, part_title in PART_TITLES.items():
        members = [e for e in entries if e.part == part]
        if members:
            lines += ["", f"**{part_title}**", ""]
        for e in members:
            colab, kaggle = cloud_urls(notebook_in(e.rel))
            link = f"[{e.label}: {e.title}]({colab})"
            link = f"**{link}** (you are here)" if e == here else link
            lines.append(f"- {link} · [Kaggle]({kaggle})")
    return "\n".join([*lines, "", "</details>"])


def notebook_menu(
    entries: list[Entry], rel: str, in_exercises: bool = False
) -> tuple[str, str] | None:
    """(top cell, bottom cell) of the menu for the chapter folder `rel`; None if it has no entry."""
    here = next((e for e in entries if e.rel == rel), None)
    if here is None:
        return None
    links = menu_links(entries, here, in_exercises)
    return "\n\n".join(filter(None, [links, chapter_list(entries, here)])), links


def open_links(rel: str) -> str:
    """'Open in Colab' and 'Open in Kaggle' links for the chapter notebook at `rel`."""
    colab, kaggle = cloud_urls(f"{rel}/main.ipynb")
    return f"[Open in Colab]({colab}) · [Open in Kaggle]({kaggle}) (free GPU notebooks)"


def with_exercise_links(cells: list[dict], rel: str) -> list[dict]:
    """Cells with links to the exercises notebook under the `## Exercises` heading.

    A learner who reaches the end of the chapter in Colab or Kaggle opens the exercises in one
    click, already set up, instead of hunting for the file.
    """
    colab, kaggle = cloud_urls(f"{rel}/exercises/exercises.ipynb")
    links = f"[Open the exercises in Colab]({colab}) · [Open them in Kaggle]({kaggle})"
    out = []
    for cell in cells:
        if cell["kind"] == "markdown" and cell["source"].startswith("## Exercises"):
            heading, _, rest = cell["source"].partition("\n")
            cell = {**cell, "source": f"{heading}\n\n{links}\n{rest}"}
        out.append(cell)
    return out


def readme_markdown(cells: list[dict], rel: str | None = None) -> str:
    """The chapter page: markdown cells as-is, code cells as fenced Python blocks.

    With `rel`, cloud notebook links follow the title line.
    """
    parts = []
    for i, cell in enumerate(cells):
        if cell["kind"] == "markdown" and i == 0 and rel is not None:
            title, _, rest = cell["source"].partition("\n")
            parts.append(f"{title}\n\n{open_links(rel)}\n{rest}")
        elif cell["kind"] == "markdown":
            parts.append(cell["source"])
        elif cell["source"].strip():
            parts.append(f"```python\n{cell['source']}\n```")
    return README_HEADER + "\n\n".join(parts).rstrip() + "\n"


def summary_py(cells: list[dict], rel: str) -> str | None:
    """Cells tagged `summary`, plus the entry-point guard. None if there are no such cells."""
    chosen = [
        c["source"].strip("\n") for c in cells if c["kind"] == "code" and "summary" in c["tags"]
    ]
    if not chosen:
        return None
    header = (
        f'"""GENERATED from {rel}/main.py (cells tagged `summary`): edit main.py, '
        'not this file.\n\nRun: python summary.py --config configs/smoke.toml\n"""\n\n'
    )
    body = "\n\n\n".join(chosen)
    guard = '\n\n\nif __name__ == "__main__":\n    main()\n' if "def main(" in body else "\n"
    return header + body + guard


def exports(cells: list[dict], rel: str) -> dict[str, str]:
    """{module path: source} for cells tagged `export=omni/<path>.py`."""
    modules: dict[str, list[str]] = {}
    for cell in cells:
        for tag in cell["tags"]:
            if tag.startswith(EXPORT_PREFIX):
                modules.setdefault(tag[len(EXPORT_PREFIX) :], []).append(cell["source"].strip("\n"))
    header = (
        f"# GENERATED from {rel}/main.py: edit the chapter source, not this file.\n"
        f'"""Library code from {rel} (see its README for the explanation)."""\n\n'
    )
    return {path: header + "\n\n\n".join(parts) + "\n" for path, parts in modules.items()}


def render(chapter: Path, root: Path, entries: list[Entry] | None = None) -> dict[Path, str]:
    """Every generated file for one chapter: {absolute path: content}.

    `entries` lists every chapter of the repository, for the notebook menu (default: read them).
    """
    if entries is None:
        entries = read_entries(root)
    rel = chapter.relative_to(root).as_posix()
    cells = read_cells(chapter / "main.py")
    meta = read_meta(chapter)
    if "study_hours" in meta:
        cells = chapter_time.with_glance_rows(cells, meta)
    exercises = chapter / "exercises" / "exercises.py"
    if exercises.exists():
        cells = with_exercise_links(cells, rel)
    out = {
        chapter / "main.ipynb": notebook_json(
            cells, rel, chapter / "diagrams", needs_gpu(chapter), notebook_menu(entries, rel)
        ),
        chapter / "README.md": readme_markdown(cells, rel),
    }
    summary = summary_py(cells, rel)
    if summary is not None:
        out[chapter / "summary.py"] = summary
    for module, text in exports(cells, rel).items():
        out[root / module] = text
    if exercises.exists():
        out[exercises.with_suffix(".ipynb")] = notebook_json(
            read_cells(exercises), rel, menu=notebook_menu(entries, rel, in_exercises=True)
        )
    return out


def render_all(root: Path, ids: list[str] | None = None) -> dict[Path, str]:
    """Render chapters; refuse if two chapters export the same module."""
    outputs: dict[Path, str] = {}
    owners: dict[Path, str] = {}
    entries = read_entries(root)  # all chapters, even when only some are rendered
    for chapter in find_chapters(root, ids):
        for path, text in render(chapter, root, entries).items():
            if path in owners and path.suffix == ".py" and "omni" in path.parts:
                raise SystemExit(
                    f"error: {path.relative_to(root)} is exported by both "
                    f"{owners[path]} and {chapter.name}"
                )
            owners[path] = chapter.name
            outputs[path] = text
    if not ids:  # the course-wide tables list every chapter, so only a full build writes them
        metas = []
        for chapter in find_chapters(root):
            meta = read_meta(chapter)
            if "study_hours" in meta:
                metas.append({**meta, "_folder": chapter.relative_to(root).as_posix()})
        outputs.update(chapter_time.course_pages(root, metas))
    return outputs


def check(outputs: dict[Path, str], root: Path) -> list[str]:
    """Return a short diff for every generated file that is missing or out of date."""
    problems = []
    for path, expected in sorted(outputs.items()):
        rel = path.relative_to(root).as_posix()
        if not path.exists():
            problems.append(f"missing generated file: {rel}")
            continue
        actual = path.read_text(encoding="utf-8")
        if actual != expected:
            diff = list(
                difflib.unified_diff(
                    actual.splitlines(),
                    expected.splitlines(),
                    f"{rel} (on disk)",
                    f"{rel} (from source)",
                    lineterm="",
                )
            )
            shown = "\n".join(diff[:40]) + ("\n..." if len(diff) > 40 else "")
            problems.append(f"out of date: {rel}\n{shown}")
    return problems


def write(outputs: dict[Path, str], root: Path) -> None:
    """Write outputs, and copy chapter pages into docs/chapters/ for the docs site."""
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        if path.name == "README.md" and path.parent != root:  # chapter pages, not the front page
            page = root / "docs" / "chapters" / f"{path.parent.name}.md"
            page.parent.mkdir(parents=True, exist_ok=True)
            # The README lives two folders deep; the docs copy lives in docs/chapters/.
            page.write_text(text.replace("](../../docs/", "](../"), encoding="utf-8", newline="\n")


def copy_appendix_pages(root: Path) -> int:
    """Copy README-only appendices into docs/appendix/ for the docs site; return how many."""
    count = 0
    for folder in sorted((root / "appendix").glob("*")) if (root / "appendix").exists() else []:
        readme = folder / "README.md"
        if readme.exists() and not (folder / "main.py").exists():
            page = root / "docs" / "appendix" / f"{folder.name}.md"
            page.parent.mkdir(parents=True, exist_ok=True)
            text = readme.read_text(encoding="utf-8").replace("](../../docs/", "](../")
            page.write_text(text, encoding="utf-8", newline="\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Render chapters from their single source.")
    parser.add_argument("ids", nargs="*", help="chapter ids such as ch03 (default: all)")
    parser.add_argument("--check", action="store_true", help="only check; exit 3 if stale")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    parser.add_argument(
        "--render-diagrams", action="store_true", help="draw new diagrams with mermaid.ink first"
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.render_diagrams:
        print(f"build_chapters: drew {render_diagrams(root, args.ids or None)} new diagram(s)")
    outputs = render_all(root, args.ids or None)
    if args.check:
        problems = check(outputs, root) + [
            f"missing diagram picture: {path.relative_to(root).as_posix()} "
            "(run: python tools/build_chapters.py --render-diagrams)"
            for path, _ in missing_diagrams(root, args.ids or None)
        ]
        for p in problems:
            print(p)
        if problems:
            print(
                f"\n{len(problems)} generated file(s) are stale. "
                "Run: python tools/build_chapters.py"
            )
            return 3
        print(f"build_chapters: {len(outputs)} generated files are up to date")
        return 0
    write(outputs, root)
    pages = copy_appendix_pages(root) if not args.ids else 0
    print(f"build_chapters: wrote {len(outputs)} files (+{pages} appendix pages for the docs site)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
