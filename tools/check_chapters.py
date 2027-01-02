"""Check every chapter against the rules in contracts/chapter-anatomy.md and data-model.md.

Usage:
    python tools/check_chapters.py                 # all chapters
    python tools/check_chapters.py ch03            # one chapter
    python tools/check_chapters.py --staleness-only

Checks (letters match task T031):
    a  anatomy: required files exist
    b  chapter.toml fields and values
    c  library module ownership and import order
    d  reused components are registered
    e  dataset cards and sample size budget
    f  exercises include at least one warm-up and one core exercise
    g  boundary artifacts exist in artifacts/manifest.toml
    h  speech chapters include the responsible-use callout
    i  readability (tools/readability.py), also for docs/*.md and README-only appendices
    j  summary entry point: main(argv=None), and no __main__ guard in main.py
    k  verified/published chapters have measured values in docs/targets.md
    l  --staleness-only: only report chapters not re-verified in 6 months
    m  no unfilled template markers (TODO(fill))
    n  the chapter links to the feedback form
    o  every bold term (bold marks a new term) has an entry in docs/glossary.md
    p  notebook code (main.py, exercises.py) does not use __file__: notebooks do not define it
    q  the "At a glance" table has a Tracks row and no hand-written time rows: build_chapters.py
       writes those from chapter.toml (study_hours, compute)

Each problem names the chapter and what is missing. Exit code 3 when anything fails.
Standard library only, so it runs without installing the project.
"""

import argparse
import ast
import datetime as dt
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readability  # noqa: E402  (sibling module in tools/)

REPO_ROOT = Path(__file__).resolve().parents[1]
STALE_DAYS = 183
UNFILLED = "TODO(fill)"
TRACKS = {"laptop", "single_gpu", "scale_up", "practitioner"}
TRACK_VALUES = {"required", "optional", "skip"}
PARTS = {"0", "I", "II", "III", "IV", "V", "appendix"}
STATUSES = {"planned", "drafted", "verified", "published", "stale", "failing"}
REUSABLE = {"vision_encoder", "audio_encoder", "speech_codec"}
SPEECH_CHAPTERS = {"ch16", "ch17", "ch18", "ch23"}
SAMPLES_BUDGET_BYTES = 20 * 1024 * 1024
NON_VERBS = {
    "the",
    "a",
    "an",
    "this",
    "these",
    "your",
    "you",
    "how",
    "what",
    "why",
    "about",
    "understanding",
    "introduction",
    "overview",
    "learning",
    "basics",
}
REQUIRED_FILES = [
    "chapter.toml",
    "main.py",
    "main.ipynb",
    "README.md",
    "summary.py",
    "configs/smoke.toml",
    "exercises/exercises.py",
    "exercises/exercises.ipynb",
    "solutions/solutions.py",
    "tests/test_reference.py",
    "tests/test_smoke.py",
    "expected/outputs.md",
]
TRAINING_FILES = ["configs/full.toml", "tests/test_overfit.py"]
# Hardware a full run may name: build_chapters.py derives the other GPUs' times from these.
FULL_RUN_HARDWARE = {"laptop-cpu", "rtx4090-24gb"}
GENERATED_GLANCE_ROWS = re.compile(
    r"^# \| \*\*(Reading time|Compute|Your time|Runs on|Full run)\*\* \|", re.M
)
REQUIRED_KEYS = [
    "id",
    "slug",
    "title",
    "part",
    "order",
    "objectives",
    "prerequisites",
    "reading_minutes",
    "study_hours",
    "gives",
    "tracks",
    "compute",
    "exports",
    "boundary_in",
    "boundary_out",
    "references",
    "reused_components",
    "status",
    "last_verified",
]


@dataclass
class Chapter:
    """A chapter folder and its parsed metadata."""

    path: Path
    meta: dict

    @property
    def id(self) -> str:
        """The chapter id, e.g. ch03."""
        return str(self.meta.get("id", self.path.name.split("_")[0]))

    @property
    def order(self) -> float:
        """Reading order."""
        return float(self.meta.get("order", id_order(self.id)))


def id_order(chapter_id: str) -> float:
    """Order implied by an id: ch07 -> 7, appendices sort after chapters."""
    m = re.match(r"ch(\d+)$", chapter_id)
    return float(m.group(1)) if m else 100.0


def load_chapters(root: Path) -> list[Chapter]:
    """Every chapter or appendix folder that has a chapter.toml."""
    chapters = []
    for toml_path in sorted(
        [*root.glob("chapters/*/chapter.toml"), *root.glob("appendix/*/chapter.toml")]
    ):
        with open(toml_path, "rb") as f:
            chapters.append(Chapter(toml_path.parent, tomllib.load(f)))
    return chapters


def github_anchors(markdown: str) -> set[str]:
    """GitHub-style heading anchors of a markdown document."""
    anchors = set()
    for line in markdown.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            text = re.sub(r"[^\w\- ]", "", m.group(1).strip().lower())
            anchors.add(text.replace(" ", "-"))
    return anchors


# --------------------------------------------------------------------------------------------
# Individual checks. Each returns a list of problem strings (without the chapter prefix).
# --------------------------------------------------------------------------------------------


def check_anatomy(ch: Chapter) -> list[str]:
    """(a) Required files, allowing training-only files to be absent when compute.full = 'none'."""
    trains = ch.meta.get("compute", {}).get("full") != "none"
    required = REQUIRED_FILES + (TRAINING_FILES if trains else [])
    problems = [f"[a] missing {rel}" for rel in required if not (ch.path / rel).exists()]
    if trains and not any(
        (ch.path / "expected" / n).exists() for n in ("reference_log.jsonl", "PENDING")
    ):
        problems.append(
            "[a] missing expected/reference_log.jsonl (or expected/PENDING with an owner)"
        )
    return problems


def check_metadata(ch: Chapter, all_ids: dict[str, float], anchors: set[str]) -> list[str]:
    """(b) chapter.toml fields."""
    m, problems = ch.meta, []
    missing = [k for k in REQUIRED_KEYS if k not in m]
    if missing:
        return [f"[b] chapter.toml is missing keys: {', '.join(missing)}"]
    prefix = ch.path.name.split("_")[0]
    folder_id = f"app{prefix}" if ch.path.parent.name == "appendix" else prefix
    if not re.match(r"^(ch\d{2}|app[A-Z])$", m["id"]) or m["id"] != folder_id:
        problems.append(f"[b] id {m['id']!r} must be chNN or appX and match the folder prefix")
    if len(m["title"]) > 60:
        problems.append(f"[b] title is {len(m['title'])} characters (limit 60)")
    if m["part"] not in PARTS:
        problems.append(f"[b] part must be one of {sorted(PARTS)}")
    if m["status"] not in STATUSES:
        problems.append(f"[b] status must be one of {sorted(STATUSES)}")
    objectives = m["objectives"]
    if not 3 <= len(objectives) <= 6:
        problems.append(f"[b] objectives: need 3–6 items, found {len(objectives)}")
    for obj in objectives:
        first = obj.split()[0] if obj.split() else ""
        if UNFILLED not in obj and (not first[:1].isupper() or first.lower() in NON_VERBS):
            problems.append(f"[b] objective should start with a verb: {obj!r}")
    for pre in m["prerequisites"]:
        if all_ids.get(pre, id_order(pre)) >= ch.order:
            problems.append(f"[b] prerequisite {pre} must come before this chapter")
    tracks = m["tracks"]
    if set(tracks) != TRACKS or not set(tracks.values()) <= TRACK_VALUES:
        problems.append(f"[b] tracks must define {sorted(TRACKS)} as required/optional/skip")
    smoke = m["compute"].get("smoke", {})
    if smoke.get("hardware") != "laptop-cpu" or not smoke.get("minutes", 99) < 10:
        problems.append("[b] compute.smoke must be on laptop-cpu and take < 10 minutes")
    if m["compute"].get("notebook") not in ("cpu", "gpu"):
        problems.append(
            '[b] compute.notebook must be "cpu" or "gpu": the cloud runtime the notebook needs'
        )
    full = m["compute"].get("full")
    if full != "none" and not (
        isinstance(full, dict) and {"hardware", "hours", "memory_gb", "cost_usd"} <= set(full)
    ):
        problems.append(
            "[b] compute.full must be 'none' or list hardware, hours, memory_gb, cost_usd"
        )
    elif isinstance(full, dict) and full["hardware"] not in FULL_RUN_HARDWARE:
        problems.append(f"[b] compute.full.hardware must be one of {sorted(FULL_RUN_HARDWARE)}")
    t4 = m["compute"].get("t4")
    if t4 is not None and not (isinstance(t4, dict) and {"text", "short"} <= set(t4)):
        problems.append("[b] compute.t4 must give text (the sentence) and short (the roadmap cell)")
    hours = m["study_hours"]
    if not isinstance(hours, (int, float)) or hours * 60 < m["reading_minutes"]:
        problems.append("[b] study_hours must be a number of hours, at least the reading time")
    if not isinstance(m["gives"], str) or not 0 < len(m["gives"]) <= 90:
        problems.append("[b] gives: what the learner has at the end, in at most 90 characters")
    concept = m["id"].startswith("ch") and m["id"] != "ch00"
    refs = [r for r in m["references"] if UNFILLED not in r]
    if concept and len(m["references"]) < 3:
        problems.append(f"[b] references: concept chapters need ≥ 3, found {len(m['references'])}")
    for ref in refs:
        anchor = ref.split("#", 1)[1] if "#" in ref else ""
        if not ref.startswith("docs/resources.md#") or anchor not in anchors:
            problems.append(f"[b] reference {ref!r} is not an anchor in docs/resources.md")
    try:
        verified = dt.date.fromisoformat(str(m["last_verified"]))
    except ValueError:
        return problems + ["[b] last_verified must be a date YYYY-MM-DD"]
    if m["status"] == "published" and (dt.date.today() - verified).days > STALE_DAYS:
        problems.append(f"[b] stale: last verified {verified}, more than 6 months ago")
    return problems


def export_tags(ch: Chapter) -> list[str]:
    """Modules this chapter's main.py exports, from its cell tags."""
    cells = readability.parse_percent((ch.path / "main.py").read_text(encoding="utf-8"))
    return sorted({t.split("=", 1)[1] for c in cells for t in c.tags if t.startswith("export=")})


def imported_modules(ch: Chapter) -> set[str]:
    """`omni.*` modules imported by the chapter's code cells."""
    cells = readability.parse_percent((ch.path / "main.py").read_text(encoding="utf-8"))
    found = set()
    for cell in cells:
        if cell.kind != "code":
            continue
        try:
            tree = ast.parse("\n".join(cell.lines))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {a.name for a in node.names if a.name.startswith("omni.")}
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("omni"):
                found.add(node.module)
                found |= {f"{node.module}.{a.name}" for a in node.names}
    return found


def check_ownership(chapters: list[Chapter]) -> dict[str, list[str]]:
    """(c) One owner per module; exports match tags; imports only from earlier chapters."""
    problems: dict[str, list[str]] = {}
    owners: dict[str, list[Chapter]] = {}
    for ch in chapters:
        if not (ch.path / "main.py").exists():
            continue
        tags = export_tags(ch)
        declared = sorted(ch.meta.get("exports", []))
        if tags != declared:
            problems.setdefault(ch.id, []).append(
                f"[c] chapter.toml exports {declared} but main.py exports {tags}"
            )
        for module in tags:
            owners.setdefault(module, []).append(ch)
    for module, chs in owners.items():
        if len(chs) > 1:
            names = ", ".join(c.id for c in chs)
            for c in chs:
                problems.setdefault(c.id, []).append(
                    f"[c] no module may be written by two chapters: {module} ({names})"
                )
    by_module = {m[:-3].replace("/", "."): chs[0] for m, chs in owners.items()}
    for ch in chapters:
        if not (ch.path / "main.py").exists():
            continue
        for module in imported_modules(ch):
            owner = by_module.get(module)
            if owner is not None and owner.order > ch.order:
                problems.setdefault(ch.id, []).append(
                    f"[c] imports {module}, which is owned by a later chapter ({owner.id})"
                )
    return problems


def check_reused(ch: Chapter, registry: set[str]) -> list[str]:
    """(d) Only the registered reusable components."""
    bad = [
        r for r in ch.meta.get("reused_components", []) if r not in registry or r not in REUSABLE
    ]
    return [
        f"[d] reused component {r!r} is not one of {sorted(REUSABLE)} in omni/components.toml"
        for r in bad
    ]


def read_card(path: Path) -> dict:
    """TOML front matter between `+++` lines at the top of a dataset card."""
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^\+\+\+\n(.*?)\n\+\+\+", text, re.S)
    return tomllib.loads(m.group(1)) if m else {}


def check_cards(root: Path) -> list[str]:
    """(e) Dataset cards and the bundled-sample size budget (repo-wide)."""
    problems = []
    cards = {}
    for path in sorted((root / "data" / "cards").glob("*.md")):
        if path.name.startswith("_"):
            continue
        card = read_card(path)
        cards[card.get("id", path.stem)] = card
        for key in ("id", "modality", "source_url", "license", "noncommercial", "languages"):
            if key not in card:
                problems.append(f"[e] dataset card {path.name} is missing `{key}`")
        nc_license = "NC" in str(card.get("license", "")).upper().replace("-", " ").split()
        if nc_license and not card.get("noncommercial"):
            problems.append(f"[e] {path.name}: NC license must set noncommercial = true")
        if (card.get("noncommercial") or card.get("gated")) and not card.get("alternative"):
            problems.append(f"[e] {path.name}: gated or non-commercial cards need an `alternative`")
    defaults = [*root.glob("speedrun/configs/*.toml"), *root.glob("chapters/*/configs/*.toml")]
    for cfg_path in defaults:
        with open(cfg_path, "rb") as f:
            mixture = tomllib.load(f).get("data", {}).get("mixture", [])
        for entry in mixture:
            if cards.get(entry.get("card"), {}).get("noncommercial"):
                problems.append(
                    f"[e] {cfg_path.relative_to(root)} uses non-commercial card "
                    f"{entry['card']!r}; it may never be a default"
                )
    samples = root / "data" / "samples"
    total = (
        sum(p.stat().st_size for p in samples.rglob("*") if p.is_file()) if samples.exists() else 0
    )
    if total > SAMPLES_BUDGET_BYTES:
        problems.append(f"[e] data/samples is {total / 1e6:.1f} MB (budget ≤ 20 MB total)")
    return problems


def check_exercises(ch: Chapter) -> list[str]:
    """(f) At least one warm-up and one core exercise."""
    path = ch.path / "exercises" / "exercises.py"
    if not path.exists():
        return []
    levels = {
        lvl.strip().lower().replace("-", "")
        for lvl in re.findall(
            r"Exercise\s+\w+\.e\d+\s*\(([^)]+)\)", path.read_text(encoding="utf-8")
        )
    }
    missing = [lvl for lvl in ("warmup", "core") if lvl not in levels]
    return [
        f"[f] exercises need at least one {lvl} exercise (heading 'Exercise chNN.eK ({lvl})')"
        for lvl in missing
    ]


def manifest_ids(root: Path) -> set[str]:
    """Artifact ids listed in artifacts/manifest.toml."""
    path = root / "artifacts" / "manifest.toml"
    if not path.exists():
        return set()
    with open(path, "rb") as f:
        return {a["id"] for a in tomllib.load(f).get("artifact", [])}


def check_entry_point(ch: Chapter) -> list[str]:
    """(j) The last summary cell defines main(argv=None) with a docstring; no __main__ guard."""
    text = (ch.path / "main.py").read_text(encoding="utf-8")
    problems = []
    if re.search(r"^if __name__ == [\"']__main__[\"']", text, re.M):
        problems.append('[j] main.py must not contain an `if __name__ == "__main__"` guard')
    summary = [
        c for c in readability.parse_percent(text) if c.kind == "code" and "summary" in c.tags
    ]
    if not summary:
        return problems + ["[j] no cells are tagged `summary`"]
    tree = ast.parse("\n".join(summary[-1].lines))
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    ok = mains and [a.arg for a in mains[0].args.args] == ["argv"] and ast.get_docstring(mains[0])
    if not ok:
        problems.append("[j] the last `summary` cell must define main(argv=None) with a docstring")
    return problems


def pending_targets(root: Path) -> dict[str, int]:
    """{chapter id: number of rows still `pending`} from docs/targets.md."""
    path = root / "docs" / "targets.md"
    counts: dict[str, int] = {}
    if not path.exists():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) >= 5 and re.match(r"^(ch\d{2}|app[A-Z])$", cols[3]) and "pending" in cols[4]:
            counts[cols[3]] = counts.get(cols[3], 0) + 1
    return counts


FEEDBACK_FORM = "discussions/new?category=chapter-feedback"
LABEL_END = (":", ".", "?", "!")  # bold labels such as **Exact:** are not terms


def term_keys(term: str) -> set[str]:
    """Spellings a term may match: lower case, hyphens as spaces, with or without (ABBR)."""
    t = " ".join(term.lower().replace("\u2013", "-").replace("-", " ").replace("`", "").split())
    forms = {t, re.sub(r"\s*\([^)]*\)", "", t)} | set(re.findall(r"\(([^)]*)\)", t))
    keys = set()
    for form in (" ".join(f.split()) for f in forms):
        if form:
            keys |= {
                form,
                re.sub(r"ies$", "y", form),
                re.sub(r"s$", "", form),
                re.sub(r"es$", "", form),
            }
    return keys


def glossary_keys(root: Path) -> set[str]:
    """Every spelling of every **Term.** in docs/glossary.md."""
    path = root / "docs" / "glossary.md"
    if not path.exists():
        return set()
    heads = re.findall(r"^\*\*(.+?)\.\*\*", path.read_text(encoding="utf-8"), re.M)
    return set().union(*(term_keys(h) for h in heads)) if heads else set()


def check_glossary_terms(ch: Chapter, keys: set[str]) -> list[str]:
    """(o) Bold terms in prose cells that the glossary does not define."""
    cells = readability.parse_percent((ch.path / "main.py").read_text(encoding="utf-8"))
    problems, seen, fence = [], set(), False
    for line in (ln for c in cells if c.kind == "markdown" for ln in c.lines):
        stripped = line.strip()
        fence = fence != stripped.startswith("```")
        if fence or stripped.startswith(("|", "#", "```")):
            continue  # tables, headings and code
        line = re.sub(r"^\*\*[^*]+\*\*(?=\s*\(|:|$)", "", stripped)  # a label: **Expected output**
        for term in re.findall(r"\*\*([^*]+?)\*\*", line):
            term = term.strip()
            if term and not term.endswith(LABEL_END) and term not in seen:
                seen.add(term)
                if not term_keys(term) & keys:
                    problems.append(f"[o] bold term {term!r} is missing from docs/glossary.md")
    return problems


def check_unfilled(ch: Chapter) -> list[str]:
    """(m) Template markers that still need real content."""
    generated = {ch.path / "README.md", ch.path / "summary.py"}  # copies of main.py
    hits = [
        p.relative_to(ch.path).as_posix()
        for p in sorted(ch.path.rglob("*"))
        if p.is_file()
        and p.suffix in {".py", ".toml", ".md"}
        and p not in generated
        and UNFILLED in p.read_text(encoding="utf-8", errors="ignore")
    ]
    return [f"[m] unfilled template content in {h}" for h in hits]


def check_glance(ch: Chapter) -> list[str]:
    """(q) The At a glance table: a Tracks row to put the time rows above, none written by hand."""
    source = (ch.path / "main.py").read_text(encoding="utf-8")
    problems = []
    start = source.find("# ## At a glance")
    block = source[start : source.find("# %%", start)] if start >= 0 else ""
    if "# | **Tracks** |" not in block:
        problems.append("[q] the '## At a glance' table needs a '| **Tracks** |' row")
    for row in GENERATED_GLANCE_ROWS.findall(source):
        problems.append(
            f"[q] remove the '{row}' row: build_chapters.py writes it from chapter.toml"
        )
    return problems


def check_notebook_paths(ch: Chapter) -> list[str]:
    """(p) No `__file__` in code that runs as a notebook: Colab, Kaggle and Jupyter lack it."""
    problems = []
    for path in (ch.path / "main.py", ch.path / "exercises" / "exercises.py"):
        if not path.exists():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue  # the tests report broken code more clearly
        lines = sorted(
            {n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "__file__"}
        )
        where = path.relative_to(ch.path).as_posix()
        problems += [
            f"[p] {where}:{n} uses __file__, which notebooks do not define: "
            "use REPO_ROOT from omni.core.paths"
            for n in lines
        ]
    return problems


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------


def run_checks(root: Path, ids: list[str] | None = None) -> list[str]:
    """Run every check; return 'chNN: problem' strings."""
    chapters = load_chapters(root)
    all_ids = {c.id: c.order for c in chapters}
    resources = root / "docs" / "resources.md"
    anchors = github_anchors(resources.read_text(encoding="utf-8")) if resources.exists() else set()
    registry_path = root / "omni" / "components.toml"
    registry = (
        set(tomllib.loads(registry_path.read_text(encoding="utf-8")))
        if registry_path.exists()
        else set()
    )
    artifacts = manifest_ids(root)
    pending = pending_targets(root)
    glossary = glossary_keys(root)
    ownership = check_ownership(chapters)
    seen_ids: set[str] = set()
    out: list[str] = []
    for ch in chapters:
        if ids and ch.id not in ids:
            continue
        problems = check_anatomy(ch) + check_metadata(ch, all_ids, anchors)
        if ch.id in seen_ids:
            problems.append(f"[b] id {ch.id} is used by more than one folder")
        seen_ids.add(ch.id)
        problems += ownership.get(ch.id, []) + check_reused(ch, registry) + check_exercises(ch)
        problems += [
            f"[g] boundary_in {a!r} is not in artifacts/manifest.toml"
            for a in ch.meta.get("boundary_in", [])
            if a not in artifacts
        ]
        if (ch.path / "main.py").exists():
            if ch.id in SPEECH_CHAPTERS and "Responsible use" not in (
                ch.path / "main.py"
            ).read_text(encoding="utf-8"):
                problems.append("[h] speech chapters need the '> ⚠️ Responsible use' callout")
            problems += [f"[i] {v}" for v in readability.check(ch.path, root)]
            problems += check_entry_point(ch) + check_glance(ch)
            if FEEDBACK_FORM not in (ch.path / "main.py").read_text(encoding="utf-8"):
                problems.append("[n] add the '## Feedback' section with the feedback form link")
            if glossary:
                problems += check_glossary_terms(ch, glossary)
        if ch.meta.get("status") in ("verified", "published") and pending.get(ch.id):
            problems.append(f"[k] {pending[ch.id]} row(s) in docs/targets.md are still pending")
        problems += check_unfilled(ch) + check_notebook_paths(ch)
        out += [f"{ch.id}: {p}" for p in problems]
    if not ids:
        out += [f"repo: {p}" for p in check_cards(root)]
        out += [
            f"docs: [i] {v}" for page in learner_pages(root) for v in readability.check(page, root)
        ]
    return out


def learner_pages(root: Path) -> list[Path]:
    """docs/*.md plus README-only appendices: learner-facing prose outside chapters."""
    pages = sorted((root / "docs").glob("*.md")) if (root / "docs").exists() else []
    for folder in sorted((root / "appendix").glob("*")) if (root / "appendix").exists() else []:
        if (folder / "README.md").exists() and not (folder / "chapter.toml").exists():
            pages.append(folder / "README.md")
    return pages


def staleness(root: Path) -> list[str]:
    """(l) Verified or published chapters whose last_verified is older than 6 months."""
    out = []
    for ch in load_chapters(root):
        if ch.meta.get("status") not in ("verified", "published", "stale"):
            continue
        verified = dt.date.fromisoformat(str(ch.meta["last_verified"]))
        age = (dt.date.today() - verified).days
        if age > STALE_DAYS:
            out.append(f"{ch.id}: last verified {verified} ({age} days ago); please re-verify")
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Check chapters against the curriculum rules.")
    parser.add_argument("ids", nargs="*", help="chapter ids such as ch03 (default: all)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    parser.add_argument(
        "--staleness-only",
        action="store_true",
        help="only report chapters not re-verified in 6 months",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    problems = staleness(root) if args.staleness_only else run_checks(root, args.ids or None)
    for p in problems:
        print(p)
    count = len(load_chapters(root))
    if problems:
        print(f"\ncheck_chapters: {len(problems)} problem(s)")
        return 3
    print(f"check_chapters: {count} chapter(s), all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
