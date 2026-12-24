"""Check every link in docs/resources.md and record when they were last checked.

Usage:
    python tools/check_links.py [--file docs/resources.md] [--workers 8]

It tries a HEAD request, then a GET if the server refuses HEAD. It prints the broken links and
updates the "Links last checked" line at the top of the file. Exit code 1 if any link is broken.
Standard library only.
"""

import argparse
import datetime as dt
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = REPO_ROOT / "docs" / "resources.md"
STAMP_PREFIX = "> Links last checked:"
USER_AGENT = "omni-from-scratch-linkcheck/1.0"


def extract_urls(markdown: str) -> list[str]:
    """Unique http(s) URLs from markdown links and bare URLs, in order of appearance."""
    found = re.findall(r"\]\((https?://[^)\s]+)\)", markdown)
    found += re.findall(r"(?<![(\[])\bhttps?://[^\s)>\]|]+", markdown)
    seen, out = set(), []
    for url in found:
        url = url.rstrip(".,;")
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def url_ok(url: str, timeout: float = 20.0) -> bool:
    """True if the URL answers with a non-error status (HEAD, then GET)."""
    for method in ("HEAD", "GET"):
        request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status < 400:
                    return True
        except urllib.error.HTTPError as exc:
            if exc.code not in (403, 405, 429) or method == "GET":
                return exc.code in (403, 429)  # bot protection or rate limit: not a broken link
        except (urllib.error.URLError, TimeoutError, OSError):
            if method == "GET":
                return False
    return False


def stamp(markdown: str, ok: int, broken: int, today: dt.date) -> str:
    """Insert or replace the 'Links last checked' line right after the title."""
    line = f"{STAMP_PREFIX} {today.isoformat()} ({ok} ok, {broken} broken)"
    lines = markdown.splitlines()
    lines = [ln for ln in lines if not ln.startswith(STAMP_PREFIX)]
    insert_at = 1 if lines and lines[0].startswith("# ") else 0
    lines[insert_at:insert_at] = ["", line] if insert_at else [line, ""]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text) + "\n"


def main(argv: list[str] | None = None, checker=url_ok) -> int:
    """Check all links; update the stamp; return 1 if any link is broken."""
    parser = argparse.ArgumentParser(description="Check links in a markdown file.")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    text = args.file.read_text(encoding="utf-8")
    urls = extract_urls(text)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = dict(zip(urls, pool.map(checker, urls), strict=True))
    broken = [u for u, ok in results.items() if not ok]
    for url in broken:
        print(f"broken: {url}")
    args.file.write_text(
        stamp(text, len(urls) - len(broken), len(broken), dt.date.today()), encoding="utf-8"
    )
    print(f"check_links: {len(urls)} links, {len(broken)} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
