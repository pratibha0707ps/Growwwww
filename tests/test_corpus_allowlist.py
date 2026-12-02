"""Phase 0 gates. These must stay green for the life of the project."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from config.corpus import (
    EXPECTED_PAGE_COUNT,
    allowed_urls,
    load_corpus,
    page_by_url,
    require_allowed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_corpus_allowlist_size() -> None:
    corpus = load_corpus()
    assert len(corpus.pages) == EXPECTED_PAGE_COUNT == 5
    assert corpus.amc == "HDFC Mutual Fund"


def test_corpus_urls_are_official_and_unique() -> None:
    corpus = load_corpus()
    urls = [page.url for page in corpus.pages]
    assert len(urls) == len(set(urls))
    for url in urls:
        assert url.startswith(corpus.allowed_prefix)
        assert corpus.allowed_host in url


def test_corpus_slugs_unique() -> None:
    slugs = [page.slug for page in load_corpus().pages]
    assert len(slugs) == len(set(slugs))


def test_require_allowed_rejects_external_url() -> None:
    with pytest.raises(ValueError):
        require_allowed("https://example.com/blog/hdfc-fund")


def test_require_allowed_accepts_corpus_url() -> None:
    url = sorted(allowed_urls())[0]
    assert require_allowed(url) == url
    assert page_by_url(url) is not None


def test_no_source_url_literals_outside_corpus_yaml() -> None:
    """Allowlist enforcement is structural: no module may hard-code a source URL."""
    offenders: list[str] = []
    py_files = list((REPO_ROOT / "src").rglob("*.py")) + list((REPO_ROOT / "config").rglob("*.py"))
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        if re.search(r"groww\.in/mutual-funds", text):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == [], f"source URL literals found in: {offenders}"


def test_corpus_yaml_is_the_only_corpus_definition() -> None:
    yaml_files = [p for p in REPO_ROOT.rglob("corpus*.y*ml") if ".venv" not in p.parts]
    assert yaml_files == [REPO_ROOT / "config" / "corpus.yaml"]
