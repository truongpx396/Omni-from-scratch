"""Tests for tools/chapter_time.py: the time rows and the course-wide tables."""

import build_chapters
import chapter_time
import pytest


def meta(full, notebook="gpu", **compute):
    """A chapter.toml, as parsed, with the fields the time rows read."""
    return {
        "id": "ch05",
        "title": "Pretraining",
        "part": "I",
        "order": 5,
        "gives": "a model that writes",
        "reading_minutes": 75,
        "study_hours": 5,
        "compute": {
            "notebook": notebook,
            "full": full,
            "smoke": {"hardware": "laptop-cpu", "minutes": 1.5},
            **compute,
        },
    }


GPU_RUN = {"hardware": "rtx4090-24gb", "hours": 3.0, "memory_gb": 18.0, "cost_usd": 1.2}


@pytest.mark.parametrize(
    ("hours", "text"),
    [
        (0.001, "a few seconds"),
        (0.2 / 60, "10 seconds"),
        (0.05, "3 minutes"),
        (0.5, "30 minutes"),
        (1.0, "1 hour"),
        (19.04, "19 hours"),
        (152.3, "150 hours"),
    ],
)
def test_durations_are_rounded_like_a_plan(hours, text):
    assert chapter_time.duration(hours) == text


def test_other_gpus_are_scaled_from_the_estimator():
    assert chapter_time.slower("rtx4090-24gb") == 1
    assert 6 < chapter_time.slower("t4-16gb") < 7  # fp16 peak times the utilization measured
    assert 1.3 < chapter_time.slower("l4-24gb") < 1.4


def test_your_time_and_machine_time_are_separate_rows():
    rows = chapter_time.glance_rows(meta(GPU_RUN)).splitlines()
    assert [r.split("|")[1].strip() for r in rows] == [
        "**Your time**",
        "**Runs on**",
        "**Full run**",
    ]
    assert "about 5 hours" in rows[0] and "75 minutes" in rows[0]
    assert "Colab (T4 GPU) or Kaggle (GPU T4 x2)" in rows[1] and "about 2 minutes" in rows[1]


def test_a_gpu_full_run_names_rented_gpus_and_a_free_t4():
    text = chapter_time.full_run(meta(GPU_RUN)["compute"])
    assert "About 3 hours on one 24 GB GPU" in text and "US$1.20" in text
    assert "about 4 hours on an L4 or A10G" in text
    assert "free T4 (Colab or Kaggle): about 19 hours" in text
    assert "--resume auto" in text  # longer than one free session
    assert "18 GB" in text and "accumulate gradients" in text  # more than a T4's 16 GB


def test_a_run_longer_than_the_free_weekly_hours_says_to_rent():
    long = {**GPU_RUN, "hours": 12.0, "memory_gb": 16.0}
    text = chapter_time.full_run(meta(long)["compute"])
    assert "more than Kaggle's 30 free GPU hours a week" in text
    assert "accumulate" not in text


def test_a_chapter_can_replace_the_t4_estimate_and_add_notes():
    compute = meta(GPU_RUN, t4={"text": "It does not fit a T4.", "short": "not on a T4"})
    compute["compute"]["full_note"] = "The pro tier differs."
    text = chapter_time.full_run(compute["compute"])
    assert "It does not fit a T4." in text and "19 hours" not in text
    assert text.endswith("The pro tier differs.")
    assert chapter_time.short_full_run(compute["compute"]).endswith("not on a T4")


def test_cpu_and_no_full_run():
    text = chapter_time.full_run(
        {"full": {"hardware": "laptop-cpu", "hours": 3.0, "memory_gb": 12.0, "cost_usd": 0}}
    )
    assert text == "about 3 hours on a laptop CPU, with about 12 GB of memory. No GPU needed."
    assert chapter_time.full_run({"full": "none"}).startswith("none")
    assert "CPU runtime" in chapter_time.runs_on(meta("none", notebook="cpu")["compute"])


def test_rows_go_above_the_tracks_row():
    cell = {
        "kind": "markdown",
        "source": "## At a glance\n\n| | |\n|---|---|\n| **You need** | x |\n| **Tracks** | all |",
        "tags": [],
    }
    (out,) = chapter_time.with_glance_rows([cell], meta(GPU_RUN))
    lines = out["source"].splitlines()
    assert lines.index("| **You need** | x |") < 5 < lines.index("| **Tracks** | all |")
    assert lines[5].startswith("| **Your time** |")


def test_pace_table_adds_up_the_chapters():
    metas = [
        {**meta(GPU_RUN), "id": "ch05", "order": 5, "study_hours": 20},
        {**meta("none"), "id": "ch23", "order": 23, "study_hours": 100},
        {**meta({**GPU_RUN, "hours": 24.0, "cost_usd": 9.6}), "id": "ch24", "order": 24},
    ]
    table = chapter_time.pace_table(metas)
    assert "| **Your time** | about 20 hours | about 125 hours |" in table
    assert "| At 10 hours a week | 2 weeks | about 3 months |" in table
    assert "fits the full runs of chapters" not in table or "05" in table


def test_fill_replaces_only_the_named_blocks():
    text = (
        "a\n<!-- BEGIN GENERATED: x -->\nold\n<!-- END GENERATED: x -->\n"
        "<!-- BEGIN GENERATED: y -->\nkeep\n<!-- END GENERATED: y -->\n"
    )
    out = chapter_time.fill(text, {"x": "new"})
    assert "new" in out and "old" not in out and "keep" in out


def test_build_puts_the_rows_in_the_chapter_page(repo):
    readme = (repo / "chapters" / "ch99_demo" / "README.md").read_text(encoding="utf-8")
    assert "| **Your time** | about 1 hour:" in readme
    assert readme.index("**Your time**") < readme.index("**Tracks**")


def test_build_fills_the_roadmap_and_check_sees_drift(repo):
    roadmap = repo / "docs" / "roadmap.md"
    roadmap.write_text(
        "# Roadmap\n\n<!-- BEGIN GENERATED: roadmap-table -->\n"
        "<!-- END GENERATED: roadmap-table -->\n",
        encoding="utf-8",
    )
    outputs = build_chapters.render_all(repo)
    assert (
        "| V | 99 | Adding numbers | a function that adds two numbers | 1 h | none |"
        in (outputs[roadmap])
    )
    assert any("docs/roadmap.md" in p for p in build_chapters.check(outputs, repo))
    build_chapters.write(outputs, repo)
    assert not build_chapters.check(build_chapters.render_all(repo), repo)
    assert not (repo / "docs" / "chapters" / "repo.md").exists()  # the front page is not copied
