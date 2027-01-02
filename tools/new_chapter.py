"""Create a new chapter from templates/chapter/ (the pilot-derived scaffold).

Usage:
    python tools/new_chapter.py ch07 data --title "Data at scale"
    python tools/new_chapter.py appC references --title "References"

It copies the template to `chapters/<id>_<slug>/` (or `appendix/<letter>_<slug>/`), fills in
the placeholders, and renders the generated files of every chapter, because each notebook's menu
lists them all. The new chapter fails `check_chapters.py`
only where the template says `TODO(fill)`.
"""

import argparse
import datetime as dt
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_chapters  # noqa: E402  (sibling module in tools/)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "templates" / "chapter"
PARTS = [(1, "0"), (10, "I"), (12, "II"), (15, "III"), (19, "IV"), (24, "V")]


def part_for(number: int) -> str:
    """The curriculum part a chapter number belongs to (spec Chapter Map)."""
    for last, part in PARTS:
        if number <= last:
            return part
    return "V"


def create(chapter_id: str, slug: str, title: str | None = None, root: Path = REPO_ROOT) -> Path:
    """Copy the template, fill placeholders, render generated files; return the new folder."""
    chapter_match = re.fullmatch(r"ch(\d{2})", chapter_id)
    appendix_match = re.fullmatch(r"app([A-Z])", chapter_id)
    if not (chapter_match or appendix_match):
        raise SystemExit("error: id must look like ch07 or appC")
    if not re.fullmatch(r"[a-z0-9_]+", slug):
        raise SystemExit("error: slug must use lowercase letters, digits and underscores")
    if chapter_match:
        number = int(chapter_match.group(1))
        dest = root / "chapters" / f"{chapter_id}_{slug}"
        values = {"NUM": f"{number:02d}", "ORDER": str(number), "PART": part_for(number)}
    else:
        letter = appendix_match.group(1)
        dest = root / "appendix" / f"{letter}_{slug}"
        values = {"NUM": letter, "ORDER": str(100 + ord(letter) - ord("A")), "PART": "appendix"}
    if dest.exists():
        raise SystemExit(f"error: {dest.relative_to(root)} already exists")
    values |= {
        "ID": chapter_id,
        "SLUG": slug,
        "TODAY": dt.date.today().isoformat(),
        "TITLE": title or slug.replace("_", " ").capitalize(),
    }
    shutil.copytree(TEMPLATE, dest)
    for path in dest.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            for key, value in values.items():
                text = text.replace("{{" + key + "}}", value)
            path.write_text(text, encoding="utf-8", newline="\n")
    outputs = build_chapters.render_all(root)  # all of them: the new chapter joins every menu
    build_chapters.write(outputs, root)
    return dest


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Create a chapter from the template.")
    parser.add_argument("id", help="ch07 or appC")
    parser.add_argument("slug", help="folder name after the id, e.g. data")
    parser.add_argument("--title", help="chapter title (default: from the slug)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    args = parser.parse_args(argv)
    dest = create(args.id, args.slug, args.title, args.root.resolve())
    print(f"created {dest}. Next: fill every TODO(fill), then run tools/check_chapters.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
