"""Tests for tools/build_chapters.py (task T015)."""

import base64
import json
import subprocess
import sys

import build_chapters
import check_chapters


def chapter(repo):
    """Path of the fixture chapter inside the temporary repo."""
    return repo / "chapters" / "ch99_demo"


def test_notebook_has_no_outputs_and_fixed_ids(repo):
    nb = json.loads((chapter(repo) / "main.ipynb").read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    ids = [c["id"] for c in nb["cells"]]
    numbered = [f"cell-{i}" for i in range(1, len(ids) - 3)]
    assert ids == ["cell-0", "chapter-menu", "cloud-setup", *numbered, "chapter-menu-end"]


def cell_source(path, cell_id):
    """The text of one cell of a notebook file."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    return next("".join(c["source"]) for c in nb["cells"] if c["id"] == cell_id)


def test_notebook_starts_with_the_cloud_setup_cell(repo):
    """Colab and Kaggle users get a cell that clones the repo and moves into the chapter."""
    nb = json.loads((chapter(repo) / "main.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code")  # the first code cell
    assert cell["metadata"]["tags"] == ["cloud-setup"]
    source = "".join(cell["source"])
    assert "google.colab" in source and "KAGGLE_KERNEL_RUN_TYPE" in source
    assert 'os.path.join(repo, "chapters/ch99_demo")' in source
    compile(source, "cloud-setup", "exec")  # valid Python


def test_cloud_cell_says_which_runtime_the_notebook_needs(repo):
    """GPU hours go to notebooks that train; the exercises always run on a CPU."""

    def cloud_source(path):
        return cell_source(path, "cloud-setup")

    assert "NEEDS_GPU = False" in cloud_source(chapter(repo) / "main.ipynb")
    edit_toml = chapter(repo) / "chapter.toml"
    edit_toml.write_text(
        edit_toml.read_text(encoding="utf-8").replace('notebook = "cpu"', 'notebook = "gpu"'),
        encoding="utf-8",
    )
    build_chapters.write(build_chapters.render_all(repo), repo)
    assert "NEEDS_GPU = True" in cloud_source(chapter(repo) / "main.ipynb")
    assert "NEEDS_GPU = False" in cloud_source(chapter(repo) / "exercises" / "exercises.ipynb")
    source = cloud_source(chapter(repo) / "main.ipynb")
    assert "KEEP_RUNS_ON_DRIVE = False" in source and "MyDrive/omni-runs" in source
    compile(source, "cloud-setup", "exec")


def test_readme_links_to_colab_and_kaggle(repo):
    text = (chapter(repo) / "README.md").read_text(encoding="utf-8")
    title, links = text.splitlines()[1], text.splitlines()[3]
    assert title == "# Chapter 99: Adding numbers"
    assert "colab.research.google.com/github/" in links and "chapters/ch99_demo/main.ipynb" in links
    assert "kaggle.com/kernels/welcome?src=https://github.com/" in links


def test_exercises_section_links_to_the_exercises_notebook(repo):
    """In Colab or Kaggle, the end of a chapter opens its exercises in one click."""
    exercises = "chapters/ch99_demo/exercises/exercises.ipynb"
    readme = (chapter(repo) / "README.md").read_text(encoding="utf-8")
    nb = json.loads((chapter(repo) / "main.ipynb").read_text(encoding="utf-8"))
    cell = next(
        "".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("## Exercises")
    )
    for text in (readme.split("## Exercises", 1)[1], cell):
        links = text.split("\n")[2]
        assert links.startswith("[Open the exercises in Colab](https://colab.research.google.com/")
        assert exercises in links and "kaggle.com/kernels/welcome?src=https://github.com/" in links


def colab(notebook):
    return (
        f"https://colab.research.google.com/github/{build_chapters.REPO_SLUG}/blob/main/{notebook}"
    )


def test_menu_links_to_the_neighbours_and_lists_every_chapter(repo, add_chapter):
    """From any notebook, one click opens the previous, the next, or any other chapter."""
    add_chapter(repo, "ch97_first", "ch97", 97)
    middle = add_chapter(repo, "ch98_middle", "ch98", 98)
    for folder in ("ch97_first", "ch98_middle"):  # two chapters may not export the same module
        source = repo / "chapters" / folder / "main.py"
        text = source.read_text(encoding="utf-8")
        source.write_text(text.replace("omni/demo/adder.py", f"omni/demo/{folder}.py"), "utf-8")
    build_chapters.write(build_chapters.render_all(repo), repo)

    top = cell_source(middle / "main.ipynb", "chapter-menu")
    bottom = cell_source(middle / "main.ipynb", "chapter-menu-end")
    line = bottom.splitlines()[0]
    assert top.startswith(bottom) and line.startswith("**Colab:** ← [Chapter 97: Adding numbers]")
    first, last = (colab(f"chapters/{c}/main.ipynb") for c in ("ch97_first", "ch99_demo"))
    exercises = colab("chapters/ch98_middle/exercises/exercises.ipynb")
    assert line.index(first) < line.index(exercises) < line.index(last)
    assert bottom.splitlines()[2].startswith("**Kaggle:** ← [Chapter 97")

    folded = top.split("<details>", 1)[1]
    assert "**Part V: Omni**" in folded and folded.count("(you are here)") == 1
    for folder in ("ch97_first", "ch98_middle", "ch99_demo"):
        assert f"]({colab(f'chapters/{folder}/main.ipynb')})" in folded
    assert "**[Chapter 98: Adding numbers](" in folded

    # The first chapter has no previous one, and the last has no next one.
    ends = [
        cell_source(repo / "chapters" / c / "main.ipynb", "chapter-menu-end")
        for c in ("ch97_first", "ch99_demo")
    ]
    assert "←" not in ends[0] and "→" in ends[0]
    assert "←" in ends[1] and "→" not in ends[1]


def test_exercises_menu_links_back_to_the_chapter(repo):
    menu = cell_source(chapter(repo) / "exercises" / "exercises.ipynb", "chapter-menu")
    assert f"[Back to Chapter 99]({colab('chapters/ch99_demo/main.ipynb')})" in menu
    assert "[Exercises]" not in menu


def test_every_part_has_a_menu_title():
    """A part without a title would silently drop its chapters from the menu."""
    assert set(build_chapters.PART_TITLES) == check_chapters.PARTS


DIAGRAM = "## Plan\n\n```mermaid\nflowchart LR\n    A[Text] --> B[Model]\n```\n\nDone."
CODE = "flowchart LR\n    A[Text] --> B[Model]"
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><text>Text, Model</text></svg>'


def test_notebook_diagrams_are_pictures(tmp_path):
    """Colab shows ```mermaid as code, so notebooks get a picture; the alt text names the boxes."""
    linked = build_chapters.mermaid_as_picture(DIAGRAM, tmp_path)
    code = base64.urlsafe_b64encode(CODE.encode()).decode()
    assert linked == f"## Plan\n\n![Diagram: Text, Model](https://mermaid.ink/svg/{code})\n\nDone."

    build_chapters.diagram_file(tmp_path, CODE).write_bytes(SVG)
    embedded = build_chapters.mermaid_as_picture(DIAGRAM, tmp_path)
    data = base64.b64encode(SVG).decode()
    picture = f"![Diagram: Text, Model](data:image/svg+xml;base64,{data})"
    assert embedded == f"## Plan\n\n{picture}\n\nDone."


def test_render_diagrams_stores_new_pictures_and_drops_old_ones(repo, capsys):
    source = chapter(repo) / "main.py"
    source.write_text(
        source.read_text(encoding="utf-8")
        + "\n# %% [markdown]\n# ## Plan\n#\n# ```mermaid\n# flowchart LR\n"
        "#     A[Text] --> B[Model]\n# ```\n",
        encoding="utf-8",
    )
    stale = chapter(repo) / "diagrams" / "000000000000.svg"
    stale.parent.mkdir()
    stale.write_bytes(SVG)
    assert build_chapters.main(["--root", str(repo), "--check"]) == 3
    assert "missing diagram picture: chapters/ch99_demo/diagrams/" in capsys.readouterr().out

    assert build_chapters.render_diagrams(repo, fetch=lambda code: SVG) == 1
    assert not stale.exists()
    assert build_chapters.diagram_file(chapter(repo) / "diagrams", CODE).read_bytes() == SVG
    build_chapters.write(build_chapters.render_all(repo), repo)
    assert build_chapters.main(["--root", str(repo), "--check"]) == 0
    notebook = (chapter(repo) / "main.ipynb").read_text(encoding="utf-8")
    assert "data:image/svg+xml;base64," in notebook


def test_readme_is_marked_generated(repo):
    text = (chapter(repo) / "README.md").read_text(encoding="utf-8")
    assert text.startswith("<!-- GENERATED from main.py")
    assert "# Chapter 99: Adding numbers" in text
    assert "```python\ndef add(a, b):" in text


def test_summary_has_only_summary_cells_and_runs(repo):
    text = (chapter(repo) / "summary.py").read_text(encoding="utf-8")
    assert "def add(a, b)" in text and "def main(argv=None)" in text
    assert 'print(f"2 + 3 = {add(2, 3)}")\n\n' not in text.split("def main")[0]  # untagged cell
    assert text.rstrip().endswith("main()")
    result = subprocess.run(
        [sys.executable, "summary.py", "--config", "configs/smoke.toml"],
        cwd=chapter(repo),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2 + 3 = 5"


def test_export_cells_become_a_library_module(repo):
    module = repo / "omni" / "demo" / "adder.py"
    text = module.read_text(encoding="utf-8")
    assert text.startswith("# GENERATED from chapters/ch99_demo/main.py")
    assert "def add(a, b):" in text
    assert "def main" not in text  # only cells tagged export=omni/demo/adder.py


def test_exercises_notebook_is_rendered(repo):
    assert (chapter(repo) / "exercises" / "exercises.ipynb").exists()


def test_chapter_pages_are_copied_for_the_docs_site(repo):
    assert (repo / "docs" / "chapters" / "ch99_demo.md").exists()


def test_check_passes_when_in_sync(repo):
    assert build_chapters.main(["--check", "--root", str(repo)]) == 0


def test_check_fails_after_hand_edit(repo, capsys):
    readme = chapter(repo) / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") + "\nhand edit\n", encoding="utf-8")
    assert build_chapters.main(["--check", "--root", str(repo)]) == 3
    assert "out of date: chapters/ch99_demo/README.md" in capsys.readouterr().out


def test_check_fails_when_a_generated_file_is_missing(repo, capsys):
    (repo / "omni" / "demo" / "adder.py").unlink()
    assert build_chapters.main(["--check", "--root", str(repo)]) == 3
    assert "missing generated file: omni/demo/adder.py" in capsys.readouterr().out


def test_rendering_is_deterministic(repo):
    first = build_chapters.render_all(repo)
    second = build_chapters.render_all(repo)
    assert first == second
