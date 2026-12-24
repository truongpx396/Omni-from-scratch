"""Tests for tools/check_links.py (task T034). No network: the checker is replaced."""

import datetime as dt

import check_links

DOC = """# Resources

- [nanoGPT](https://github.com/karpathy/nanoGPT) and https://example.com/bare.
- [again](https://github.com/karpathy/nanoGPT)
| [table link](https://example.org/table) |
"""


def test_extract_urls_unique_in_order():
    assert check_links.extract_urls(DOC) == [
        "https://github.com/karpathy/nanoGPT",
        "https://example.org/table",
        "https://example.com/bare",
    ]


def test_stamp_is_inserted_then_replaced():
    first = check_links.stamp(DOC, 3, 0, dt.date(2026, 12, 24))
    assert first.splitlines()[2] == "> Links last checked: 2026-12-24 (3 ok, 0 broken)"
    second = check_links.stamp(first, 2, 1, dt.date(2027, 1, 1))
    assert second.count("Links last checked") == 1
    assert "2027-01-01 (2 ok, 1 broken)" in second


def test_main_reports_broken_links(tmp_path, capsys):
    path = tmp_path / "resources.md"
    path.write_text(DOC, encoding="utf-8")
    code = check_links.main(["--file", str(path)], checker=lambda url: "example.org" not in url)
    assert code == 1
    assert "broken: https://example.org/table" in capsys.readouterr().out
    assert "1 broken" in path.read_text(encoding="utf-8")
