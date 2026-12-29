"""Checks that package version, docs, and catalog stay in sync."""

import json
import re
import tomllib
from pathlib import Path

import quail_b

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "quail_b" / "plans" / "catalog.json"

DEFAULT_COUNT_PATTERNS = (
    re.compile(r"\bbenchmark of (\d+) AI SQL queries\b"),
    re.compile(r"\bcontains (\d+) such queries\b"),
    re.compile(r"\bdefault (\d+) queries\b"),
    re.compile(r"\bThe (\d+) queries\b"),
    re.compile(r"\ball (\d+)(?: benchmark| queries|\b)"),
)


def _catalog() -> list[dict]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def _expand_ranges(text: str, prefixes: tuple[str, ...]) -> set[str]:
    """Expand 'PREFIX-a to PREFIX-b' ranges and standalone 'PREFIX-n' IDs."""
    group = "|".join(re.escape(prefix) for prefix in prefixes)
    range_re = re.compile(rf"\b({group})-(\d+)\s+to\s+\1-(\d+)\b")
    ids: set[str] = set()
    for match in range_re.finditer(text):
        prefix, start, end = match.group(1), int(match.group(2)), int(match.group(3))
        ids.update(f"{prefix}-{index}" for index in range(start, end + 1))
    remainder = range_re.sub(" ", text)
    single_re = re.compile(rf"\b({group})-(\d+)\b")
    for match in single_re.finditer(remainder):
        ids.add(match.group(0))
    return ids


def _default_count_mentions(text: str) -> list[int]:
    counts = []
    for pattern in DEFAULT_COUNT_PATTERNS:
        counts.extend(int(value) for value in pattern.findall(text))
    return counts


def test_package_version_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected = pyproject["project"]["version"]
    assert quail_b.__version__ == expected, (
        f"quail_b.__version__ ({quail_b.__version__!r}) != "
        f"pyproject.toml version ({expected!r})"
    )


def test_readme_default_query_counts_and_table_match_catalog():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    catalog = _catalog()
    public_ids = {
        entry["id"] for entry in catalog
        if not entry.get("privacy")
    }
    labeled_ids = {
        entry["id"] for entry in catalog
        if not entry.get("draft") and not entry.get("privacy")
    }
    prefixes = tuple(sorted(
        {entry["id"].rsplit("-", 1)[0] for entry in catalog},
        key=len,
        reverse=True,
    ))

    counts = _default_count_mentions(readme)
    assert all(count == len(labeled_ids) for count in counts), (
        f"README.md default query counts {counts} disagree with catalog "
        f"({len(labeled_ids)})"
    )
    assert f"containing {len(public_ids)} queries" in readme

    lines = readme.splitlines()
    header = lines.index("| Dataset | Queries | Tables | Task | Labeled |")
    table_ids: set[str] = set()
    table_labeled: set[str] = set()
    for line in lines[header + 2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        table_ids.update(_expand_ranges(cells[1], prefixes))
        table_labeled.update(_expand_ranges(cells[4], prefixes))

    assert table_ids == public_ids, (
        f"README.md query table disagrees with catalog: "
        f"extra={sorted(table_ids - public_ids)}, "
        f"missing={sorted(public_ids - table_ids)}"
    )
    assert table_labeled == labeled_ids, (
        f"README.md labeled query column disagrees with catalog: "
        f"extra={sorted(table_labeled - labeled_ids)}, "
        f"missing={sorted(labeled_ids - table_labeled)}"
    )


def test_agents_md_counts_and_draft_lists_match_catalog():
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    catalog = _catalog()
    default_ids = {
        entry["id"] for entry in catalog
        if not entry.get("draft") and not entry.get("privacy")
    }
    draft_ids = {entry["id"] for entry in catalog if entry.get("draft")}
    prefixes = tuple(sorted(
        {entry["id"].rsplit("-", 1)[0] for entry in catalog},
        key=len,
        reverse=True,
    ))

    counts = _default_count_mentions(agents)
    assert counts, "AGENTS.md should state the default query count"
    assert all(count == len(default_ids) for count in counts), (
        f"AGENTS.md default query counts {counts} disagree with catalog "
        f"({len(default_ids)})"
    )

    draft_section = agents.split("Drafts are excluded", 1)[1].split(
        "Read `README.md`", 1
    )[0]
    listed_drafts = _expand_ranges(draft_section, prefixes)
    assert listed_drafts == draft_ids, (
        f"AGENTS.md draft query list disagrees with catalog: "
        f"extra={sorted(listed_drafts - draft_ids)}, "
        f"missing={sorted(draft_ids - listed_drafts)}"
    )


def test_docs_only_reference_existing_catalog_query_ids():
    catalog = _catalog()
    all_ids = {entry["id"] for entry in catalog}
    prefixes = tuple(sorted(
        {entry["id"].rsplit("-", 1)[0] for entry in catalog},
        key=len,
        reverse=True,
    ))
    id_re = re.compile(
        r"\b(" + "|".join(re.escape(prefix) for prefix in prefixes) + r")-\d+\b"
    )

    doc_paths = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    for path in doc_paths:
        relative = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8")
        unknown = sorted({match.group(0) for match in id_re.finditer(text)} - all_ids)
        assert not unknown, f"{relative} references unknown query IDs: {unknown}"
