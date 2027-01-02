"""How long each chapter takes, written from its chapter.toml (used by build_chapters.py).

Two kinds of time, kept apart on purpose:

- **Your time** (`study_hours`): reading, running the cells and doing the exercises. It is an
  estimate until the pilot study measures it.
- **Machine time** (`compute`): the smoke run, and the optional full run, which trains while you
  do something else. Full-run hours are for one RTX 4090 (`rtx4090-24gb`); the times for other
  GPUs come from the same hours, scaled by the speeds in `omni/core/estimate.py` (peak speed times
  the utilization measured or assumed there).

The rows go into every chapter's "At a glance" table; the tables go into docs/roadmap.md and the
README, between `<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->` lines.
"""

import math
import re
import textwrap
from pathlib import Path

from omni.core.estimate import HARDWARE

REFERENCE = "rtx4090-24gb"
OTHER_24GB = ("l4-24gb", "a10g-24gb")  # rented 24 GB GPUs besides the 4090
FREE_GPU = "t4-16gb"
KAGGLE_WEEKLY_HOURS = 30  # setup/cloud-notebooks.md
ONE_SESSION_HOURS = 11  # sessions end at 12 hours; leave room for setup and evaluation
PACES = (3, 5, 10)  # study hours a week, for the pace table


def slower(hardware: str, than: str = REFERENCE) -> float:
    """How many times longer a run takes on `hardware` than on `than`."""
    speed = {k: hw.peak_tflops * hw.mfu for k, hw in HARDWARE.items()}
    return speed[than] / speed[hardware]


def duration(hours: float) -> str:
    """'10 seconds', '30 minutes', '4 hours', '75 hours': rounded as a plan, not a promise."""
    seconds = hours * 3600
    if seconds < 5:
        return "a few seconds"
    if seconds < 50:
        return f"{round(seconds / 10) * 10} seconds"
    minutes = seconds / 60
    if minutes < 57:
        step = 1 if minutes < 10 else 5
        whole = max(1, round(minutes / step) * step)
        return "1 minute" if whole == 1 else f"{whole} minutes"
    whole = round(hours) if hours < 30 else round(hours / 5) * 5
    return "1 hour" if whole == 1 else f"{whole} hours"


def money(usd: float) -> str:
    """US$0.80, US$3, US$14: cents only below US$2, since the prices are rough."""
    return f"US${usd:.2f}" if usd < 2 else f"US${round(usd)}"


def free_gpu_hours(full: dict) -> float:
    """Estimated hours of a full run on a free T4, trained in fp16."""
    return full["hours"] * slower(FREE_GPU)


def smoke_text(compute: dict) -> str:
    """'about 2 minutes', with the chapter's note."""
    smoke = compute["smoke"]
    note = f" ({smoke['note']})" if smoke.get("note") else ""
    return f"about {duration(smoke['minutes'] / 60)}{note}"


def runs_on(compute: dict) -> str:
    """Where the notebook runs, and how long its smoke run takes on a laptop."""
    smoke = smoke_text(compute)
    if compute["notebook"] == "gpu":
        return (
            "a free GPU notebook: Colab (T4 GPU) or Kaggle (GPU T4 x2). On a laptop CPU the"
            f" smoke run takes {smoke}."
        )
    return (
        "a laptop CPU, or a free Colab or Kaggle notebook on a CPU runtime. The smoke run takes"
        f" {smoke}."
    )


def full_run(compute: dict) -> str:
    """The optional full run: a rented 24 GB GPU, a free T4, or what else it needs."""
    full, note = compute["full"], compute.get("full_note", "")
    if full == "none":
        return f"none: this chapter trains nothing more. {note}".strip()
    hours, gpus = full["hours"], full.get("gpus", 1)
    if full["hardware"] == "laptop-cpu":
        text = (
            f"about {duration(hours)} on a laptop CPU, with about {full['memory_gb']:g} GB of"
            " memory. No GPU needed."
        )
        return f"{text} {note}".strip()
    if full["hardware"] != REFERENCE:
        raise ValueError(f"full runs are on laptop-cpu or {REFERENCE}, not {full['hardware']}")
    where = "one 24 GB GPU" if gpus == 1 else f"{gpus} GPUs with 24 GB each"
    others = [hours * slower(k) for k in OTHER_24GB]
    prices = [h * HARDWARE[k].usd_per_hour * gpus for h, k in zip(others, OTHER_24GB, strict=True)]
    parts = [
        f"Optional, and machine time: it trains while you do something else. About"
        f" {duration(hours)} on {where}: a rented RTX 4090 (about {money(full['cost_usd'])}), or"
        f" about {duration(max(others))} on an L4 or A10G"
        f" ({money(min(prices))} to {money(max(prices))})."
    ]
    t4 = compute.get("t4", {})
    if t4.get("text"):
        parts.append(t4["text"])
    else:
        free = free_gpu_hours(full)
        if free > KAGGLE_WEEKLY_HOURS:
            parts.append(
                f"A free T4 would need about {duration(free)}, more than Kaggle's"
                f" {KAGGLE_WEEKLY_HOURS} free GPU hours a week: rent a GPU for this one."
            )
        else:
            sessions = (
                ", over more than one session: keep checkpoints and continue with `--resume auto`"
                if free > ONE_SESSION_HOURS
                else ""
            )
            parts.append(
                f"On a free T4 (Colab or Kaggle): about {duration(free)} in fp16 with"
                f" `precision.dtype=auto`{sessions}."
            )
            if full["memory_gb"] > HARDWARE[FREE_GPU].memory_gb:
                parts.append(
                    f"It needs about {full['memory_gb']:g} GB as configured; if a T4's 16 GB run"
                    " out, halve the batch and accumulate gradients (Chapter 08)."
                )
    if note:
        parts.append(note)
    return " ".join(parts)


def glance_rows(meta: dict) -> str:
    """The time rows of a chapter's "At a glance" table."""
    hours = meta["study_hours"]
    study = "1 hour" if hours == 1 else f"{hours:g} hours"
    return "\n".join(
        [
            f"| **Your time** | about {study}: reading takes about {meta['reading_minutes']}"
            " minutes; the rest is running the cells and doing the exercises |",
            f"| **Runs on** | {runs_on(meta['compute'])} |",
            f"| **Full run** | {full_run(meta['compute'])} |",
        ]
    )


TRACKS_ROW = re.compile(r"^\| \*\*Tracks\*\* \|", re.M)


def with_glance_rows(cells: list[dict], meta: dict) -> list[dict]:
    """Cells with the time rows put into the "At a glance" table, just above its Tracks row."""
    out = []
    for cell in cells:
        source = cell["source"]
        if cell["kind"] == "markdown" and source.startswith("## At a glance"):
            match = TRACKS_ROW.search(source)
            if match:
                source = f"{source[: match.start()]}{glance_rows(meta)}\n{source[match.start() :]}"
        out.append({**cell, "source": source})
    return out


# ------------------------------------------------------------------------------------------
# Course-wide tables
# ------------------------------------------------------------------------------------------


def number(meta: dict) -> str:
    """'05' for chapters, 'G' for appendices."""
    return meta["id"][2:] if meta["id"].startswith("ch") else meta["id"][3:]


def long_title(meta: dict) -> str:
    """The title for the course tables: `toc_title` if the chapter gives one."""
    return meta.get("toc_title", meta["title"])


def short_full_run(compute: dict) -> str:
    """The full run in a few words, for the roadmap table."""
    full = compute["full"]
    if full == "none":
        return "none"
    if full["hardware"] == "laptop-cpu":
        return f"{duration(full['hours'])} on a laptop"
    gpus = full.get("gpus", 1)
    where = "a 24 GB GPU" if gpus == 1 else f"{gpus} GPUs"
    t4 = compute.get("t4", {})
    free = free_gpu_hours(full)
    if t4.get("short"):
        tail = t4["short"]
    elif free > KAGGLE_WEEKLY_HOURS:
        tail = "rent a GPU"
    else:
        tail = f"free T4: ~{duration(free)}"
    return f"{duration(full['hours'])} on {where} · {tail}"


def chapters_only(metas: list[dict]) -> list[dict]:
    """The numbered chapters, in reading order."""
    return sorted((m for m in metas if m["part"] != "appendix"), key=lambda m: m["order"])


def roadmap_table(metas: list[dict]) -> str:
    """Every chapter: what it gives you, your time and the optional full run."""
    lines = [
        "| Part | # | Chapter | What it gives you | Your time"
        " | Full run (optional, machine time) |",
        "|---|---|---|---|---|---|",
    ]
    for m in sorted(metas, key=lambda m: m["order"]):
        part = "App." if m["part"] == "appendix" else m["part"]
        lines.append(
            f"| {part} | {number(m)} | {long_title(m)} | {m['gives']} | {m['study_hours']:g} h"
            f" | {short_full_run(m['compute'])} |"
        )
    return "\n".join(lines)


def pace_table(metas: list[dict]) -> str:
    """Totals, and how many weeks the path takes at a few weekly paces."""
    chapters = chapters_only(metas)
    total = sum(m["study_hours"] for m in chapters)
    first = sum(m["study_hours"] for m in chapters if m["order"] <= 5)
    gpu = [m["compute"]["full"] for m in chapters if m["compute"]["full"] != "none"]
    gpu = [f for f in gpu if f["hardware"] == REFERENCE]
    gpu_hours = sum(f["hours"] * f.get("gpus", 1) for f in gpu)
    cost = sum(f["cost_usd"] for f in gpu)
    free = [
        number(m)
        for m in chapters
        if m["compute"]["full"] != "none"
        and m["compute"]["full"]["hardware"] == REFERENCE
        and not m["compute"].get("t4", {}).get("text")
        and free_gpu_hours(m["compute"]["full"]) <= KAGGLE_WEEKLY_HOURS
    ]
    lines = [
        f"| | Chapters 00 to 05 | All {len(chapters)} chapters |",
        "|---|---|---|",
        f"| **Your time** | about {first:g} hours | about {total:g} hours |",
    ]
    for pace in PACES:
        lines.append(f"| At {pace} hours a week | {weeks(first / pace)} | {weeks(total / pace)} |")
    if not gpu:
        return "\n".join(lines)
    capstone = [m["compute"]["full"]["hours"] for m in chapters if m["id"] == "ch24"]
    summary = (
        f"Full runs are optional machine time on top: about {duration(gpu_hours)} of GPU time on"
        f" rented 24 GB GPUs, about {round(cost)} dollars at 4090 prices"
        + (f", of which the capstone is {capstone[0]:g}." if capstone else ".")
        + f" A free T4 is about {slower(FREE_GPU):.0f} times slower than a 4090."
    )
    if free:
        listed = free[0] if len(free) == 1 else f"{', '.join(free[:-1])} and {free[-1]}"
        summary += (
            f" Within Kaggle's {KAGGLE_WEEKLY_HOURS} free GPU hours a week it fits the full runs"
            f" of chapters {listed}."
        )
    return "\n".join(lines) + "\n\n" + textwrap.fill(summary, width=100)


def weeks(n: float) -> str:
    """'1 week', '8 weeks', 'about 6 months'."""
    n = max(1, math.ceil(n))
    if n < 13:
        return "1 week" if n == 1 else f"{n} weeks"
    return f"about {round(n / 4.35)} months"


def toc_table(metas: list[dict]) -> str:
    """The README's table of contents, with each chapter's time."""
    lines = [
        "| Part | # | Chapter | Your time | Main notebook | Summary script | All code |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in chapters_only(metas):
        folder = m["_folder"]
        lines.append(
            f"| {m['part']} | {number(m)} | {long_title(m)} | {m['study_hours']:g} h"
            f" | [main.ipynb]({folder}/main.ipynb) | [summary.py]({folder}/summary.py)"
            f" | [folder]({folder}) |"
        )
    return "\n".join(lines)


GENERATED = re.compile(
    r"(<!-- BEGIN GENERATED: (?P<name>[a-z-]+) -->\n)(?:.*?\n)?(<!-- END GENERATED: (?P=name) -->)",
    re.S,
)


def fill(text: str, blocks: dict[str, str]) -> str:
    """Text with each generated block replaced; blocks it does not name stay as they are."""

    def replace(m: re.Match) -> str:
        name = m.group("name")
        return f"{m.group(1)}{blocks[name]}\n{m.group(3)}" if name in blocks else m.group(0)

    return GENERATED.sub(replace, text)


def course_pages(root: Path, metas: list[dict]) -> dict[Path, str]:
    """README.md and docs/roadmap.md with their generated tables, if they have the markers."""
    blocks = {
        "chapter-table": toc_table(metas),
        "roadmap-table": roadmap_table(metas),
        "pace-table": pace_table(metas),
    }
    out = {}
    for rel in ("README.md", "docs/roadmap.md"):
        path = root / rel
        if path.exists():
            text = path.read_text(encoding="utf-8")
            if GENERATED.search(text):
                out[path] = fill(text, blocks)
    return out
