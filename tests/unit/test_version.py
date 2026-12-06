"""One version number: the package's, repeated wherever the repo states one."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import opensatcom

ROOT = Path(__file__).resolve().parents[2]


def test_pyproject_reads_the_version_from_the_package() -> None:
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "version" not in meta["project"]
    assert "version" in meta["project"]["dynamic"]
    assert meta["tool"]["hatch"]["version"]["path"] == "src/opensatcom/__init__.py"


def test_citation_file_matches() -> None:
    cff = (ROOT / "CITATION.cff").read_text()
    assert re.search(r"^version:\s*(\S+)$", cff, re.M).group(1) == opensatcom.__version__  # type: ignore[union-attr]


def test_bibtex_entries_match() -> None:
    for doc in ("README.md", "docs/citation.md"):
        found = re.findall(r"version\s*=\s*\{([^}]*)\}", (ROOT / doc).read_text())
        assert found, doc
        assert set(found) == {opensatcom.__version__}, doc


def test_changelog_has_an_entry() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert f"## [{opensatcom.__version__}]" in changelog
