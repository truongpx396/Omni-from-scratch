"""Tests for tools/check_chapters.py (task T016)."""

import build_chapters
import check_chapters


def problems(repo, *ids):
    """Run every check on the temporary repo."""
    return check_chapters.run_checks(repo, list(ids) or None)


def edit(path, old, new):
    """Replace text in a file (the change must apply)."""
    text = path.read_text(encoding="utf-8")
    assert old in text, old
    path.write_text(text.replace(old, new), encoding="utf-8")


def chapter_toml(repo):
    """The fixture chapter's metadata file."""
    return repo / "chapters" / "ch99_demo" / "chapter.toml"


def test_valid_fixture_passes(repo):
    assert problems(repo) == []
    assert check_chapters.main(["--root", str(repo)]) == 0


def test_missing_anatomy_file(repo):
    (repo / "chapters" / "ch99_demo" / "tests" / "test_smoke.py").unlink()
    assert any("missing tests/test_smoke.py" in p for p in problems(repo))
    assert check_chapters.main(["--root", str(repo)]) == 3


def test_module_exported_by_two_chapters(repo, add_chapter):
    add_chapter(repo, "ch98_copy", "ch98", 98)
    build_chapters.write(build_chapters.render(repo / "chapters" / "ch98_copy", repo), repo)
    found = problems(repo)
    assert any("ch98:" in p and "no module may be written by two chapters" in p for p in found)
    assert any("ch99:" in p and "no module may be written by two chapters" in p for p in found)


def test_import_from_a_later_chapter(repo, add_chapter):
    early = add_chapter(repo, "ch50_early", "ch50", 50)
    edit(early / "chapter.toml", 'exports = ["omni/demo/adder.py"]', "exports = []")
    edit(
        early / "main.py",
        '# %% tags=["summary", "export=omni/demo/adder.py"]\ndef add(a, b):',
        '# %% tags=["summary"]\nfrom omni.demo.adder import add as _add\n\n\ndef add(a, b):',
    )
    build_chapters.write(build_chapters.render(early, repo), repo)
    found = problems(repo, "ch50")
    assert any("owned by a later chapter (ch99)" in p for p in found)


def test_too_few_references(repo):
    edit(chapter_toml(repo), '  "docs/resources.md#3-papers",\n', "")
    assert any("references" in p and "found 2" in p for p in problems(repo))


def test_reference_must_be_a_real_anchor(repo):
    edit(chapter_toml(repo), "#3-papers", "#9-nowhere")
    assert any("9-nowhere" in p for p in problems(repo))


def test_old_last_verified_is_stale(repo):
    edit(chapter_toml(repo), 'status = "drafted"', 'status = "published"')
    edit(chapter_toml(repo), 'last_verified = "2026-12-24"', 'last_verified = "2020-01-01"')
    assert any("stale" in p for p in problems(repo))
    assert check_chapters.main(["--root", str(repo), "--staleness-only"]) == 3


def test_unregistered_reused_component(repo):
    edit(chapter_toml(repo), "reused_components = []", 'reused_components = ["magic_encoder"]')
    assert any("magic_encoder" in p and "[d]" in p for p in problems(repo))


def test_exercises_need_warmup_and_core(repo):
    exercises = repo / "chapters" / "ch99_demo" / "exercises" / "exercises.py"
    edit(exercises, "(core)", "(stretch)")
    assert any("[f]" in p and "core" in p for p in problems(repo))


def test_boundary_in_must_be_in_manifest(repo):
    edit(chapter_toml(repo), "boundary_in = []", 'boundary_in = ["ch01/nothing"]')
    assert any("ch01/nothing" in p and "manifest" in p for p in problems(repo))
    edit(chapter_toml(repo), '["ch01/nothing"]', '["ch98/demo-checkpoint"]')
    assert problems(repo) == []


def test_entry_point_rules(repo):
    main_py = repo / "chapters" / "ch99_demo" / "main.py"
    edit(main_py, "def main(argv=None):", "def main(args=None):")
    assert any("[j]" in p for p in problems(repo))


def test_main_guard_is_not_allowed_in_main_py(repo):
    main_py = repo / "chapters" / "ch99_demo" / "main.py"
    main_py.write_text(
        main_py.read_text(encoding="utf-8") + '\n# %%\nif __name__ == "__main__":\n    main()\n',
        encoding="utf-8",
    )
    assert any("[j]" in p and "guard" in p for p in problems(repo))


def test_verified_chapter_needs_measured_targets(repo):
    edit(chapter_toml(repo), 'status = "drafted"', 'status = "verified"')
    assert problems(repo) == []
    edit(repo / "docs" / "targets.md", "| 1.0 |", "| pending |")
    assert any("[k]" in p for p in problems(repo))


def test_noncommercial_card_needs_flag_and_alternative(repo):
    card = repo / "data" / "cards" / "demo-text.md"
    edit(card, 'license = "CC-BY-4.0"', 'license = "CC BY-NC 4.0"')
    assert any("noncommercial = true" in p for p in problems(repo))
    edit(card, "noncommercial = false", "noncommercial = true")
    assert any("alternative" in p for p in problems(repo))


def test_readability_problems_are_reported(repo):
    main_py = repo / "chapters" / "ch99_demo" / "main.py"
    edit(main_py, "Then you count them.", "Then you simply count them.")
    assert any("[i]" in p and "simply" in p for p in problems(repo))


def test_unfilled_template_markers(repo):
    edit(chapter_toml(repo), '"Add two numbers by hand"', '"TODO(fill): Add numbers"')
    assert any("[m] unfilled template content in chapter.toml" in p for p in problems(repo))


def test_docs_and_readme_only_appendices_are_checked(repo):
    (repo / "docs" / "bad.md").write_text("# Bad\n\nYou simply do it.\n", encoding="utf-8")
    appendix = repo / "appendix" / "B_math"
    appendix.mkdir(parents=True)
    (appendix / "README.md").write_text("# Math\n\nIt is obviously true.\n", encoding="utf-8")
    found = problems(repo)
    assert any("docs/bad.md" in p and "simply" in p for p in found)
    assert any("appendix/B_math/README.md" in p and "obviously" in p for p in found)


def test_notebook_code_must_not_use_dunder_file(repo):
    """Colab, Kaggle and Jupyter do not define __file__, so the notebook would stop there."""
    exercises = repo / "chapters" / "ch99_demo" / "exercises" / "exercises.py"
    exercises.write_text(
        exercises.read_text(encoding="utf-8") + "\n# %%\nfrom pathlib import Path\n\n"
        "HERE = Path(__file__).parent\n",
        encoding="utf-8",
    )
    found = problems(repo)
    assert any("[p] exercises/exercises.py:" in p and "REPO_ROOT" in p for p in found)


def test_notebook_runtime_is_required(repo):
    edit(chapter_toml(repo), 'notebook = "cpu"', 'notebook = "tpu"')
    assert any("compute.notebook" in p for p in problems(repo))


def test_chapter_needs_the_feedback_link(repo):
    main = repo / "chapters" / "ch99_demo" / "main.py"
    main.write_text(main.read_text(encoding="utf-8").split("# ## Feedback")[0], encoding="utf-8")
    problems = check_chapters.run_checks(repo, ["ch99"])
    assert any("[n]" in p and "feedback form" in p for p in problems), problems


def test_bold_terms_need_a_glossary_entry(repo):
    main = repo / "chapters" / "ch99_demo" / "main.py"
    text = main.read_text(encoding="utf-8").replace(
        "you will add two numbers", "you will add two **integers** and two **sums**"
    )
    main.write_text(text, encoding="utf-8")
    (repo / "docs" / "glossary.md").write_text(
        "# Glossary\n\nIntro.\n\n**Integer (int).** A whole number. [99]\n", encoding="utf-8"
    )
    problems = [p for p in check_chapters.run_checks(repo, ["ch99"]) if "[o]" in p]
    assert problems == ["ch99: [o] bold term 'sums' is missing from docs/glossary.md"], problems


def test_term_keys_match_plurals_hyphens_and_abbreviations():
    keys = check_chapters.term_keys("Key-value (KV) cache")
    assert {"key value cache", "kv"} <= keys
    assert check_chapters.term_keys("micro-batches") & check_chapters.term_keys("Micro-batch")
