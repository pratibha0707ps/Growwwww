"""Answer-level validators (Phase 5).

These are the code half of the guardrails: prompts ask for compliance, but every
answer is checked here before it can leave the service.
"""

from __future__ import annotations

import re

from config.corpus import allowed_urls
from src.guardrails.intent import contains_advice_language

DEFAULT_MAX_SENTENCES = 3

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def split_sentences(text: str) -> list[str]:
    """Small, deterministic sentence splitter (no NLP dependency)."""
    stripped = text.strip()
    if not stripped:
        return []
    parts = re.split(r"(?<=[.!?])\s+", stripped)
    return [part.strip() for part in parts if part.strip()]


def validate_citation(url: str, allowlist: set[str] | None = None) -> bool:
    """The citation must be one of the five corpus URLs."""
    allowlist = allowlist if allowlist is not None else allowed_urls()
    return bool(url) and url in allowlist


def validate_sentence_count(text: str, max_sentences: int = DEFAULT_MAX_SENTENCES) -> bool:
    sentences = split_sentences(text)
    return bool(sentences) and len(sentences) <= max_sentences


def validate_no_advice(text: str) -> bool:
    return not contains_advice_language(text)


def validate_no_urls(text: str) -> bool:
    """Answer prose must not contain a second link; the citation is a field."""
    return not _URL_RE.search(text)


def validate_grounded_numbers(answer: str, context: str) -> bool:
    """Every figure in the answer must appear verbatim in the retrieved context."""
    answer_numbers = _normalized_numbers(answer)
    if not answer_numbers:
        return True
    context_numbers = _normalized_numbers(context)
    return answer_numbers <= context_numbers


def _normalized_numbers(text: str) -> set[str]:
    return {match.group(0).replace(",", "") for match in _NUMBER_RE.finditer(text)}


def validate_single_citation(
    answer: str, source_url: str, allowlist: set[str] | None = None
) -> bool:
    return validate_citation(source_url, allowlist) and validate_no_urls(answer)
