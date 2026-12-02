"""Canonical refusal responses (Phase 5).

Every refusal is built here so the API and Stage 5 emit the same compliant
shape: ≤3 sentences, no URL in the prose, exactly one allowlisted citation, and
no advice language. URLs always come from `config/corpus.yaml`.
"""

from __future__ import annotations

from datetime import date

from config.corpus import PageEntry, amc_page, page_by_scheme, page_by_url, require_allowed
from src.models.schemas import AnswerResponse

# `reason` is part of the wire contract (architecture §10).
REFUSAL_MESSAGES: dict[str, str] = {
    "pii": (
        "I can't accept personal identifiers such as PAN, Aadhaar, account "
        "numbers, OTPs, emails, or phone numbers. Please ask a factual question "
        "about an HDFC Mutual Fund scheme."
    ),
    "advice": (
        "I can only share factual scheme information and can't give buy/sell "
        "recommendations."
    ),
    "performance": (
        "I can't compute or predict returns or performance. Please check the "
        "official source page for published facts."
    ),
    "out_of_scope": (
        "I can only answer questions about the approved HDFC Mutual Fund pages. "
        "Please check the official AMC page for other schemes or fund houses."
    ),
    "not_in_sources": (
        "I couldn't find that fact in my approved sources. Please check the "
        "official page for the latest details."
    ),
}


def _refusal_page(kind: str, scheme: str | None) -> PageEntry:
    if kind == "performance" and scheme:
        page = page_by_scheme(scheme)
        if page is not None:
            return page
    return amc_page()


def refusal_response(
    kind: str,
    last_updated: date,
    *,
    scheme: str | None = None,
    intent: str | None = None,
    url: str | None = None,
    reason: str | None = None,
) -> AnswerResponse:
    """Build a compliant refusal. `url` overrides the page choice when the
    retrieval result already carries a corpus-derived fallback."""
    page = _refusal_page(kind, scheme)
    source_url = require_allowed(url) if url else page.url
    source_title = page.title
    if url and url != page.url:
        matched = page_by_url(url)
        if matched is not None:
            source_title = matched.title

    return AnswerResponse(
        type="refusal",
        answer=REFUSAL_MESSAGES[kind],
        source_url=source_url,
        source_title=source_title,
        last_updated=last_updated,
        intent=intent,
        reason=reason or kind,
    )
