"""Shared data contracts.

`source_url` is mandatory on every artifact: the PRD's "one citation link per
answer" is enforced at the type level, not left to prompt luck.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

DISCLAIMER = "Facts-only. No investment advice."

# PRD §5 / architecture §5 — the supported factual intents.
INTENT_TAGS: tuple[str, ...] = (
    "expense_ratio",
    "exit_load",
    "minimum_sip",
    "elss_lock_in",
    "riskometer",
    "benchmark",
    "statement_download",
    "amc_overview",
)

AnswerType = Literal["answer", "refusal"]


class Chunk(BaseModel):
    """Retrieval unit produced by Stage 2 and embedded by Stage 3."""

    chunk_id: str
    scheme: str
    section: str
    intent_tags: list[str] = Field(default_factory=list)
    text: str
    source_url: str
    page_title: str
    fetched_at: datetime
    content_hash: str


class RetrievedChunk(Chunk):
    score: float


class RetrievalResult(BaseModel):
    """Stage 4 output. `fallback_url` is always an allowlisted corpus URL and is
    used by Stage 5 when the corpus has no answer for the question."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    intent: str | None = None
    scheme: str | None = None
    filter_used: dict[str, str | None] = Field(default_factory=dict)
    ladder_step: str = "none"
    below_threshold: bool = False
    fallback_url: str | None = None


class AnswerResponse(BaseModel):
    """Wire format for POST /api/chat. See architecture §10."""

    type: AnswerType
    answer: str
    source_url: str
    source_title: str
    last_updated: date
    intent: str | None = None
    reason: str | None = None
    disclaimer: str = DISCLAIMER
