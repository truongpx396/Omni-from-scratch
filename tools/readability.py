"""Readability checks for learner-facing text (spec FR-044–FR-046, contracts/chapter-anatomy.md).

Usage:
    python tools/readability.py chapters/ch03_attention docs/roadmap.md --report

Scope:
- Chapter or appendix folder: `main.py` gets every rule; `exercises/exercises.py` and
  `solutions/solutions.py` get the prose and code rules (not the section rules).
- Markdown file (for example `docs/*.md` or a README-only appendix): prose rules only.
- Anything under `tests/` or `tools/` is skipped.

Prose means markdown text without code spans, fenced code, tables, math blocks, headings, link
targets and HTML comments. Exit code 3 when anything is violated. Pure Python, no dependencies.
"""

import argparse
import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

MAX_AVG_WORDS = 20
MAX_SENTENCE_WORDS = 35
MAX_ONE_SENTENCE_WORDS = 30
MAX_ANALOGY_SENTENCES = 3
RECAP_BULLETS = 5
MAX_CODE_CELL_LINES = 40
MAX_CODE_LINE_CHARS = 100
ALLOWED_ABBREVIATIONS = {"GPU", "CPU", "AI", "ML", "API", "RAM", "GB", "MB", "OK", "TODO"}
ROMAN_NUMERALS = {"II", "III", "IV", "VI", "VII", "VIII", "IX"}  # "Part III" is not an abbreviation
BANNED_WORDS = ("simply", "obviously", "trivially")
# Files that are lists of names rather than explanations.
EXEMPT = {"docs/resources.md": "curated list of project and paper names"}


@dataclass
class Violation:
    """One broken rule."""

    path: str
    rule: str
    message: str
    cell: int | None = None

    def __str__(self) -> str:
        where = f"{self.path} (cell {self.cell})" if self.cell is not None else self.path
        return f"{where}: [{self.rule}] {self.message}"


@dataclass
class Metrics:
    """Sentence statistics for one file."""

    path: str
    sentences: int = 0
    avg_words: float = 0.0
    max_words: int = 0
    code_cells: int = 0
    markdown_cells: int = 0


@dataclass
class Cell:
    """One cell of a percent-format file."""

    kind: str  # "markdown" or "code"
    lines: list[str]
    tags: list[str] = field(default_factory=list)
    index: int = 0


# --------------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------------


def parse_percent(text: str) -> list[Cell]:
    """Split a Jupytext percent-format file into cells. Text before the first `# %%` is ignored."""
    cells: list[Cell] = []
    current: Cell | None = None
    for line in text.splitlines():
        if line.startswith("# %%"):
            if current is not None:
                cells.append(current)
            kind = "markdown" if "[markdown]" in line else "code"
            tags_match = re.search(r"tags=\[(.*?)\]", line)
            tags = re.findall(r'"([^"]*)"', tags_match.group(1)) if tags_match else []
            current = Cell(kind, [], tags, len(cells))
        elif current is not None:
            current.lines.append(line)
    if current is not None:
        cells.append(current)
    for cell in cells:
        while cell.lines and not cell.lines[-1].strip():
            cell.lines.pop()
        if cell.kind == "markdown":
            cell.lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in cell.lines]
    return cells


def prose_lines(markdown_lines: list[str]) -> list[str]:
    """Markdown lines with fences, tables, headings, math, comments and link targets removed."""
    out, in_fence, in_math = [], False, False
    for raw in markdown_lines:
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if stripped.startswith("$$"):
            in_math = not in_math if stripped == "$$" else in_math
            continue
        if in_fence or in_math or stripped.startswith("|") or stripped.startswith("#"):
            continue
        if re.match(r"\[[^\]]+\]:\s*\S+$", stripped):
            continue  # a reference-link target: [name]: https://...
        line = re.sub(r"<!--.*?-->", "", line)
        line = re.sub(r"`[^`]*`", "X", line)
        line = re.sub(r"\$[^$]+\$", "X", line)
        line = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"https?://\S+", "LINK", line)
        line = re.sub(r"^\s*>\s?", "", line)
        out.append(line)
    return out


def sentences(lines: list[str]) -> list[str]:
    """Split prose into sentences. Each bullet or numbered item starts a new unit."""
    units, buf = [], []
    for line in lines + [""]:
        s = line.strip()
        item = re.match(r"^(?:[-*+]|\d+\.)\s+", s)
        if not s or item:
            if buf:
                units.append(" ".join(buf))
            buf = [s[item.end() :]] if item else []
        else:
            buf.append(s)
    out = []
    for unit in units:
        out += [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\"(*])", unit) if p.strip()]
    return out


def word_count(sentence: str) -> int:
    """Words in a sentence, ignoring markdown emphasis markers."""
    return len([w for w in sentence.replace("*", " ").split() if w])


# --------------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------------


def check_prose(path: str, text_lines: list[str], metrics: Metrics) -> list[Violation]:
    """Sentence length, abbreviations and banned words for a block of markdown lines."""
    found = sentences(prose_lines(text_lines))
    counts = [word_count(s) for s in found]
    metrics.sentences = len(counts)
    metrics.avg_words = round(sum(counts) / len(counts), 1) if counts else 0.0
    metrics.max_words = max(counts, default=0)
    out = []
    if metrics.avg_words > MAX_AVG_WORDS:
        out.append(
            Violation(
                path,
                "sentence-length",
                f"average {metrics.avg_words} words per sentence (limit {MAX_AVG_WORDS})",
            )
        )
    for n, s in zip(counts, found, strict=True):
        if n > MAX_SENTENCE_WORDS:
            out.append(
                Violation(
                    path,
                    "sentence-length",
                    f"{n}-word sentence (limit {MAX_SENTENCE_WORDS}): {s[:70]}...",
                )
            )
    text = " ".join(found)
    out += check_abbreviations(path, text)
    for word in BANNED_WORDS:
        if re.search(rf"\b{word}\b", text, re.IGNORECASE):
            out.append(
                Violation(path, "banned-word", f"avoid '{word}': it makes readers feel slow")
            )
    return out


def check_abbreviations(path: str, text: str) -> list[Violation]:
    """Each all-caps abbreviation must first appear as `Long Name (ABBR)`. Roman numerals pass."""
    out, seen = [], set()
    for match in re.finditer(r"\b([A-Z]{2,})s?\b", text):
        base = match.group(1)
        if base in ALLOWED_ABBREVIATIONS or base in seen or base in ROMAN_NUMERALS:
            continue
        seen.add(base)
        first_use = re.search(rf"\b{base}s?\b", text).start()
        defined_at = text.find(f"({base}")
        if defined_at == -1 or defined_at + 1 != first_use:
            out.append(
                Violation(
                    path,
                    "abbreviation",
                    f"spell out {base} on first use, like 'Full Name ({base})'",
                )
            )
    return out


def check_code_cells(path: str, cells: list[Cell]) -> list[Violation]:
    """Prose before code, cell size, line width, and docstrings."""
    out = []
    for i, cell in enumerate(cells):
        if cell.kind != "code":
            continue
        if i == 0 or cells[i - 1].kind != "markdown":
            out.append(
                Violation(
                    path,
                    "prose-before-code",
                    "add a markdown cell before this code cell explaining it",
                    i,
                )
            )
        if len(cell.lines) > MAX_CODE_CELL_LINES:
            out.append(
                Violation(
                    path,
                    "code-cell-size",
                    f"{len(cell.lines)} lines (limit {MAX_CODE_CELL_LINES})",
                    i,
                )
            )
        for n, line in enumerate(cell.lines, 1):
            if len(line) > MAX_CODE_LINE_CHARS:
                out.append(
                    Violation(
                        path,
                        "line-width",
                        f"line {n} has {len(line)} characters (limit {MAX_CODE_LINE_CHARS})",
                        i,
                    )
                )
        out += check_docstrings(path, "\n".join(cell.lines), i)
    return out


def check_docstrings(path: str, source: str, cell: int | None) -> list[Violation]:
    """Every function, including nested helpers, needs a one-line docstring (dunders exempt)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [Violation(path, "syntax", f"cannot parse code: {exc.msg}", cell)]
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("__") and node.name.endswith("__"):
            continue
        doc = ast.get_docstring(node)
        if not doc or not doc.strip().splitlines()[0].strip():
            out.append(
                Violation(
                    path, "docstring", f"function {node.name}() needs a one-line docstring", cell
                )
            )
    return out


def check_sections(path: str, text: str, cells: list[Cell]) -> list[Violation]:
    """`In one sentence`, `Everyday analogy`, and a 5-bullet `Recap` (chapter main.py only)."""
    markdown = "\n\n".join("\n".join(c.lines) for c in cells if c.kind == "markdown")
    out = []
    one = re.search(r"\*\*In one sentence:\*\*(.*?)(?:\n\s*\n|$)", markdown, re.S)
    if not one:
        out.append(Violation(path, "one-sentence", "missing '**In one sentence:**' summary"))
    elif word_count(one.group(1)) > MAX_ONE_SENTENCE_WORDS:
        out.append(
            Violation(
                path,
                "one-sentence",
                f"{word_count(one.group(1))} words (limit {MAX_ONE_SENTENCE_WORDS})",
            )
        )
    analogy = re.search(r"\*\*Everyday analogy:\*\*(.*?)(?:\n\s*\n|$)", markdown, re.S)
    if not analogy:
        out.append(Violation(path, "analogy", "missing '**Everyday analogy:**'"))
    elif len(sentences(analogy.group(1).splitlines())) > MAX_ANALOGY_SENTENCES:
        out.append(Violation(path, "analogy", f"more than {MAX_ANALOGY_SENTENCES} sentences"))
    recap = re.search(r"^## Recap\s*\n(.*?)(?=^#|\Z)", markdown, re.S | re.M)
    bullets = re.findall(r"^\s*[-*]\s+\S", recap.group(1), re.M) if recap else []
    if len(bullets) != RECAP_BULLETS:
        out.append(
            Violation(
                path,
                "recap",
                f"'## Recap' needs exactly {RECAP_BULLETS} bullets, found {len(bullets)}",
            )
        )
    return out


# --------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------


def in_scope(path: Path) -> bool:
    """Tests and tools are not learner-facing. `path` is relative to the repo root."""
    return not ({"tests", "tools"} & set(path.parts))


def check_file(path: Path, sections: bool, root: Path | None = None) -> tuple[list, Metrics]:
    """Check one percent-format `.py` file or markdown file."""
    shown = _display(path, root)
    metrics = Metrics(shown)
    if shown in EXEMPT:
        return [], metrics
    if root is not None and not in_scope(path.resolve().relative_to(root.resolve())):
        return [], metrics  # scope rules apply to files found inside a repo
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        return check_prose(shown, text.splitlines(), metrics), metrics
    cells = parse_percent(text)
    metrics.code_cells = sum(c.kind == "code" for c in cells)
    metrics.markdown_cells = sum(c.kind == "markdown" for c in cells)
    md_lines = [ln for c in cells if c.kind == "markdown" for ln in c.lines + [""]]
    violations = check_prose(shown, md_lines, metrics) + check_code_cells(shown, cells)
    if sections:
        violations += check_sections(shown, text, cells)
    return violations, metrics


def check_with_metrics(path: str | Path, root: Path | None = None) -> tuple[list, list[Metrics]]:
    """Check a chapter folder or a single file; return (violations, metrics per file)."""
    path = Path(path)
    targets = []
    if path.is_dir():
        for rel, sections in (
            ("main.py", True),
            ("exercises/exercises.py", False),
            ("solutions/solutions.py", False),
        ):
            if (path / rel).exists():
                targets.append((path / rel, sections))
        if not targets and (path / "README.md").exists():
            targets.append((path / "README.md", False))  # README-only appendix
    else:
        targets.append((path, path.name == "main.py"))
    violations, metrics = [], []
    for target, sections in targets:
        v, m = check_file(target, sections, root)
        violations += v
        metrics.append(m)
    return violations, metrics


def check(path: str | Path, root: Path | None = None) -> list[Violation]:
    """Check a chapter folder or file; return the violations."""
    return check_with_metrics(path, root)[0]


def _display(path: Path, root: Path | None) -> str:
    try:
        return path.resolve().relative_to((root or Path.cwd()).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    """Command line: check paths, print violations (and metrics with --report)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="chapter folders or files")
    parser.add_argument("--report", action="store_true", help="print metrics for every file")
    args = parser.parse_args(argv)
    all_violations = []
    for p in args.paths:
        violations, metrics = check_with_metrics(p)
        all_violations += violations
        if args.report:
            for m in metrics:
                print(
                    f"{m.path}: {m.sentences} sentences, avg {m.avg_words} words, "
                    f"longest {m.max_words}; {m.code_cells} code / {m.markdown_cells} md cells"
                )
    for v in all_violations:
        print(v)
    if not all_violations:
        print("readability: all checks passed")
    return 3 if all_violations else 0


if __name__ == "__main__":
    sys.exit(main())
