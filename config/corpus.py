"""Corpus allowlist loader.

`config/corpus.yaml` is the ONLY place source URLs (and the URL rules) may live.
Every stage, endpoint and validator must obtain URLs through this module.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

CORPUS_PATH = Path(__file__).with_name("corpus.yaml")

# PRD §4: 1 AMC page + 4 scheme pages.
EXPECTED_PAGE_COUNT = 5

PageKind = Literal["amc", "scheme"]


class PageEntry(BaseModel):
    slug: str = Field(pattern=r"^[a-z0-9-]+$")
    kind: PageKind
    title: str
    scheme: str
    url: str


class Corpus(BaseModel):
    amc: str
    allowed_host: str
    allowed_prefix: str
    pages: list[PageEntry]

    @model_validator(mode="after")
    def _validate_allowlist(self) -> Corpus:
        if len(self.pages) != EXPECTED_PAGE_COUNT:
            raise ValueError(
                f"corpus must contain exactly {EXPECTED_PAGE_COUNT} pages, "
                f"found {len(self.pages)}"
            )

        slugs = [page.slug for page in self.pages]
        urls = [page.url for page in self.pages]
        if len(set(slugs)) != len(slugs):
            raise ValueError("corpus contains duplicate slugs")
        if len(set(urls)) != len(urls):
            raise ValueError("corpus contains duplicate URLs")

        for page in self.pages:
            if not page.url.startswith(self.allowed_prefix):
                raise ValueError(
                    f"corpus URL must start with {self.allowed_prefix!r}, got {page.url!r}"
                )
        return self


@lru_cache
def load_corpus(path: Path | None = None) -> Corpus:
    source = Path(path) if path else CORPUS_PATH
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    return Corpus.model_validate(raw)


def allowed_urls() -> set[str]:
    """The citation allowlist."""
    return {page.url for page in load_corpus().pages}


def page_by_url(url: str) -> PageEntry | None:
    return next((page for page in load_corpus().pages if page.url == url), None)


def page_by_slug(slug: str) -> PageEntry | None:
    return next((page for page in load_corpus().pages if page.slug == slug), None)


def page_by_scheme(scheme: str) -> PageEntry | None:
    return next((page for page in load_corpus().pages if page.scheme == scheme), None)


def amc_page() -> PageEntry:
    return next(page for page in load_corpus().pages if page.kind == "amc")


def require_allowed(url: str) -> str:
    """Raise unless `url` is in the allowlist. Used by the citation validator."""
    if url not in allowed_urls():
        raise ValueError(f"citation URL is not in the corpus allowlist: {url!r}")
    return url
