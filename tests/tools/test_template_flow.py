"""The contributor flow (task T181): a new chapter fails where incomplete, passes when done."""

import shutil

import build_chapters
import check_chapters
import new_chapter


def test_new_chapter_names_what_is_missing_then_passes_when_complete(repo, add_chapter):
    dest = new_chapter.create("ch98", "demo", "Demo", root=repo)
    shutil.rmtree(dest / "exercises")
    problems = check_chapters.run_checks(repo, ["ch98"])
    assert "ch98: [a] missing exercises/exercises.py" in problems, problems
    assert any("[m] unfilled template content" in p for p in problems)  # TODO(fill) markers left
    # "Fill every part": put a complete chapter in its place, under the same id.
    shutil.rmtree(dest)
    done = add_chapter(repo, "ch98_demo", "ch98", 98)
    for path in (p for p in done.rglob("*") if p.is_file() and p.suffix in (".py", ".toml")):
        text = path.read_text(encoding="utf-8")  # its own module, not ch99's
        text = text.replace("omni/demo/", "omni/demo98/").replace("omni.demo.", "omni.demo98.")
        path.write_text(text, encoding="utf-8")
    build_chapters.write(build_chapters.render_all(repo), repo)
    assert check_chapters.run_checks(repo, ["ch98"]) == []


def test_the_command_line_creates_a_chapter(repo, capsys):
    assert new_chapter.main(["ch97", "notes", "--title", "Notes", "--root", str(repo)]) == 0
    assert "fill every TODO(fill)" in capsys.readouterr().out
    assert (repo / "chapters" / "ch97_notes" / "main.ipynb").exists()
