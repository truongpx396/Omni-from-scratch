"""Tests for tools/readability.py (task T017)."""

from pathlib import Path

import readability as rd

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "readability"
ROOT = Path(__file__).resolve().parents[2]

GOOD_MAIN = '''# %% [markdown]
# # Chapter 99: Demo
#
# **In one sentence:** this chapter adds two numbers.
#
# **Everyday analogy:** it is like counting apples. You put two piles together.

# %% [markdown]
# Here is the function. It returns the sum.

# %%
def add(a, b):
    """Return a + b."""
    return a + b

# %% [markdown]
# ## Recap
#
# - One.
# - Two.
# - Three.
# - Four.
# - Five.
'''


def rules(violations):
    """The set of rule names that fired."""
    return {v.rule for v in violations}


def write_main(tmp_path, text, name="main.py"):
    """Write a percent-format file into a fake chapter folder."""
    chapter = tmp_path / "chapters" / "ch99_demo"
    chapter.mkdir(parents=True, exist_ok=True)
    (chapter / name).write_text(text, encoding="utf-8")
    return chapter


def test_good_markdown_passes():
    violations, metrics = rd.check_with_metrics(FIXTURES / "good.md")
    assert violations == []
    assert 0 < metrics[0].avg_words <= 20


def test_long_sentence_is_flagged_but_tables_and_code_are_not():
    assert "sentence-length" in rules(rd.check(FIXTURES / "long_sentences.md"))
    assert rd.check(FIXTURES / "good.md") == []  # its long table and code lines are ignored


def test_abbreviations_must_be_spelled_out_first():
    found = [v.message for v in rd.check(FIXTURES / "abbreviations.md")]
    assert any("SDPA" in m for m in found)  # used before it was defined
    assert any("LLM" in m for m in found)  # plural form, never defined


def test_allow_list_is_exact():
    assert rd.ALLOWED_ABBREVIATIONS == {
        "GPU",
        "CPU",
        "AI",
        "ML",
        "API",
        "RAM",
        "GB",
        "MB",
        "OK",
        "TODO",
    }


def test_banned_words():
    assert "banned-word" in rules(rd.check(FIXTURES / "banned.md"))


def test_good_chapter_passes(tmp_path):
    assert rd.check(write_main(tmp_path, GOOD_MAIN)) == []


def test_code_cell_needs_prose_before_it(tmp_path):
    text = GOOD_MAIN.replace("    return a + b\n", "    return a + b\n\n# %%\nprint(add(1, 2))\n")
    assert "prose-before-code" in rules(rd.check(write_main(tmp_path, text)))


def test_nested_helper_needs_docstring(tmp_path):
    text = GOOD_MAIN.replace(
        '    """Return a + b."""\n    return a + b',
        '    """Return a + b."""\n    def helper(x):\n        return x\n    return helper(a) + b',
    )
    found = rd.check(write_main(tmp_path, text))
    assert any(v.rule == "docstring" and "helper" in v.message for v in found)


def test_dunder_methods_are_exempt(tmp_path):
    text = GOOD_MAIN.replace(
        'def add(a, b):\n    """Return a + b."""\n    return a + b',
        'class Box:\n    """A box."""\n\n    def __init__(self):\n        self.x = 1',
    )
    assert rd.check(write_main(tmp_path, text)) == []


def test_section_rules(tmp_path):
    long_one = GOOD_MAIN.replace(
        "this chapter adds two numbers.", "this " + "very " * 30 + "long summary."
    )
    assert "one-sentence" in rules(rd.check(write_main(tmp_path, long_one)))
    no_analogy = GOOD_MAIN.replace("**Everyday analogy:**", "Analogy:")
    assert "analogy" in rules(rd.check(write_main(tmp_path, no_analogy)))
    four = GOOD_MAIN.replace("# - Five.\n", "")
    assert "recap" in rules(rd.check(write_main(tmp_path, four)))


def test_code_cell_size_and_line_width(tmp_path):
    big = "\n".join(f"x{i} = {i}" for i in range(45))
    wide = "y = '" + "a" * 120 + "'"
    text = GOOD_MAIN.replace("    return a + b\n", f"    return a + b\n\n\n{big}\n{wide}\n")
    found = rules(rd.check(write_main(tmp_path, text)))
    assert {"code-cell-size", "line-width"} <= found


def test_section_rules_apply_only_to_main(tmp_path):
    chapter = write_main(tmp_path, GOOD_MAIN)
    (chapter / "exercises").mkdir()
    exercise = "# %% [markdown]\n# Try this. It is short.\n\n# %%\nx = 1\n"
    (chapter / "exercises" / "exercises.py").write_text(exercise, encoding="utf-8")
    assert rd.check(chapter) == []


def test_tests_and_tools_are_out_of_scope(tmp_path):
    folder = tmp_path / "tests"
    folder.mkdir()
    (folder / "notes.md").write_text((FIXTURES / "banned.md").read_text(), encoding="utf-8")
    assert rd.check(folder / "notes.md", root=tmp_path) == []


def test_report_prints_metrics(capsys):
    code = rd.main([str(ROOT / "chapters" / "ch03_attention"), "--report"])
    out = capsys.readouterr().out
    assert code == 0
    assert "avg" in out and "longest" in out


def test_violation_mentions_cell_number(tmp_path):
    text = GOOD_MAIN.replace('    """Return a + b."""\n', "")
    found = [v for v in rd.check(write_main(tmp_path, text)) if v.rule == "docstring"]
    assert found and "cell" in str(found[0])
