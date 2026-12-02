"""Deterministic intent + scheme detection for Stage 4.

This module is deliberately rule-based: retrieval must be reproducible and must
not depend on the Groq model. Phase 5 may add an LLM classifier as a *fallback*
for ambiguous questions, but that is not a Phase 4 dependency.

`detect_intent` maps a question to one of `INTENT_TAGS` (or `None`).
`detect_scheme` maps a question to one of the corpus `scheme` strings (or `None`).

Both functions are pure: no network, no filesystem writes, no globals mutated.
"""

from __future__ import annotations

import re
from functools import cache, lru_cache

from config.corpus import load_corpus

# --------------------------------------------------------------------------- #
# Intent detection
# --------------------------------------------------------------------------- #

# Strong rules are checked in this order. The order is intentional: a question
# like "expense ratio of HDFC ELSS Tax Saver Fund" must resolve to
# `expense_ratio`, not `elss_lock_in`, because it names a fund.
_STRONG_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "expense_ratio",
        (
            r"\bexpense\s*ratio\b",
            r"\btotal\s*expense\s*ratio\b",
            r"\bter\b",
            r"\bexpenses?\b",
        ),
    ),
    (
        "exit_load",
        (
            r"\bexit\s*load\b",
            r"\bexit\s*charges?\b",
            r"\bredemption\s*charges?\b",
        ),
    ),
    (
        "minimum_sip",
        (
            r"\bmin(?:imum|\.)?\s*sip\b",
            r"\bsip\s*(?:amount|minimum)\b",
            r"\bminimum\s*investment\b",
            r"\bmin\.?\s*investment\b",
        ),
    ),
    (
        "elss_lock_in",
        (
            r"\block[ -]?in\b",
            r"\blocking\s*period\b",
        ),
    ),
    (
        "riskometer",
        (
            r"\briskometer\b",
            r"\brisk\s*(?:level|profile|category|classification)\b",
            r"\bhow\s+risky\b",
        ),
    ),
    (
        "benchmark",
        (
            r"\bbenchmark\b",
            r"\bwhich\s+index\b",
            r"\btracks?\s+(?:which|an|the)\s+index\b",
            r"\bindex\s+(?:it\s+)?tracks?\b",
        ),
    ),
    (
        "statement_download",
        (
            r"\bstatements?\b",
            r"\bcapital[ -]?gain\b",
        ),
    ),
    (
        "amc_overview",
        (
            r"\babout\s+hdfc\s+mutual\s+fund\b",
            r"\basset\s+management\s+company\b",
            r"\bamc\b",
            r"\bfund\s+house\b",
            r"\btrustees?\b",
            r"\bsponsors?\b",
            r"\bhow\s+many\s+(?:schemes|funds)\b",
        ),
    ),
)

# Weak rules fire only when no strong rule matched. They are safe as fallbacks
# (e.g. "how long is ELSS locked?") but must not outrank a specific question.
_WEAK_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("minimum_sip", (r"\bsip\b",)),
    ("elss_lock_in", (r"\belss\b", r"\btax\s*saver\b", r"\btax\s*saving\b")),
    ("amc_overview", (r"\bhdfc\s+mutual\s+fund\b", r"\bhdfc\s+amc\b")),
)


@cache
def _compiled(
    rules: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    return tuple(
        (intent, re.compile("|".join(patterns), re.IGNORECASE))
        for intent, patterns in rules
    )


def detect_intent(text: str) -> str | None:
    """Return the single best-supported intent, or None when the question is
    outside the eight supported fact intents."""
    if not text or not text.strip():
        return None

    for intent, pattern in _compiled(_STRONG_RULES):
        if pattern.search(text):
            return intent
    for intent, pattern in _compiled(_WEAK_RULES):
        if pattern.search(text):
            return intent
    return None


# --------------------------------------------------------------------------- #
# Scheme detection
# --------------------------------------------------------------------------- #

# Curated aliases per corpus slug. URLs are never duplicated here: the slug is
# resolved against `config/corpus.yaml`, which remains the only source of URLs.
_ALIASES: dict[str, tuple[str, ...]] = {
    "amc-overview": (
        "amc overview",
        "hdfc mutual fund",
        "hdfc amc",
        "hdfc asset management",
        "hdfc asset management company",
        "fund house",
    ),
    "hdfc-large-cap-direct-growth": (
        "large cap",
        "hdfc large cap",
        "large cap fund",
        "hdfc large cap fund",
    ),
    "hdfc-flexi-cap-direct-growth": (
        "flexi cap",
        "flexicap",
        "hdfc flexi cap",
        "hdfc flexicap",
        "hdfc equity fund",
        "hdfc equity",
    ),
    "hdfc-elss-tax-saver-direct-growth": (
        "elss",
        "hdfc elss",
        "tax saver",
        "tax saver fund",
        "elss tax saver",
        "hdfc elss tax saver",
        "tax saving fund",
    ),
    "hdfc-mid-cap-direct-growth": (
        "mid cap",
        "midcap",
        "hdfc mid cap",
        "hdfc midcap",
        "mid cap fund",
    ),
}


def _normalize(text: str) -> str:
    """Lowercase, replace punctuation with spaces, collapse whitespace."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


@lru_cache(maxsize=1)
def _scheme_patterns() -> tuple[tuple[int, str, re.Pattern[str]], ...]:
    """Longest alias first so `hdfc elss tax saver` beats `elss`."""
    entries: list[tuple[int, str, re.Pattern[str]]] = []
    for page in load_corpus().pages:
        aliases = {page.scheme, page.title, page.slug, *_ALIASES.get(page.slug, ())}
        for alias in aliases:
            normalized = _normalize(alias)
            if not normalized:
                continue
            pattern = re.compile(rf"\b{re.escape(normalized)}\b")
            entries.append((len(normalized), page.scheme, pattern))
    entries.sort(key=lambda entry: entry[0], reverse=True)
    return tuple(entries)


def detect_scheme(text: str) -> str | None:
    """Return the corpus scheme/title the question refers to, or None."""
    if not text or not text.strip():
        return None
    normalized = _normalize(text)
    for _, scheme, pattern in _scheme_patterns():
        if pattern.search(normalized):
            return scheme
    return None


# --------------------------------------------------------------------------- #
# Corpus helper used by Stage 4/5
# --------------------------------------------------------------------------- #


def intent_page_slug(intent: str) -> str | None:
    """Intent-specific educational page when no scheme was named.

    Only `elss_lock_in` is inherently scheme-bound. Everything else falls back
    to the AMC overview (the caller handles that), except `statement_download`
    which has no source content in the corpus and therefore also uses the AMC
    page.
    """
    return "hdfc-elss-tax-saver-direct-growth" if intent == "elss_lock_in" else None


# --------------------------------------------------------------------------- #
# Phase 5 input/output guardrail phrases
# --------------------------------------------------------------------------- #

# PRD §5 FR-3 examples plus common variants. These are *input* checks: they run
# before retrieval so an advisory question never reaches the LLM.
_ADVICE_PATTERNS: tuple[str, ...] = (
    r"\bshould\s+(?:i|we)\b",
    r"\bwhich\s+(?:fund|scheme|plan|one)\b[^.?!]{0,40}\bbetter\b",
    r"\bwhich\s+is\s+better\b",
    r"\bis\s+(?:this|it|that)\s+(?:a\s+)?(?:good|safe|worth)\b",
    r"\bgood\s+(?:investment|option|choice)\b",
    r"\bfor\s+me\b",
    r"\bmy\s+portfolio\b",
    r"\brecommend\b",
    r"\bsuggest\b",
    r"\badvice\b",
    r"\bwill\s+it\s+(?:go\s+up|rise|fall|increase|decrease)\b",
    r"\bguarantee(?:d)?\b",
    r"\bbest\s+(?:fund|scheme)\b",
    r"\bworth\s+investing\b",
)

# Performance/returns requests are declined, not computed (PRD §3 non-goals).
_PERFORMANCE_PATTERNS: tuple[str, ...] = (
    r"\breturns\b",
    r"\bwhat\s+return\b",
    r"\bhow\s+much\s+return\b",
    r"\bcagr\b",
    r"\bannuali[sz]ed\b",
    r"\bperformance\b",
    r"\bhow\s+much\s+(?:will|would|can|did)\s+i\s+(?:make|earn)\b",
    r"\bprofit\b",
    r"\bcompare\b[^.?!]{0,40}\breturns\b",
    r"\boutperform\b",
    r"\b(?:1y|3y|5y|10y)\b",
)

# Another AMC / scheme / non-MF security is outside the five-page corpus.
_OUT_OF_SCOPE_PATTERNS: tuple[str, ...] = (
    r"\b(?:sbi|icici|axis|kotak|nippon|uti|mirae|dsp|franklin|aditya\s+birla|"
    r"tata|motilal|parag\s+parikh|quant|canara\s+robeco|idfc|bandhan|hsbc|"
    r"invesco|edelweiss|jm|lic|baroda|bnp|navi)\b",
    r"\b(?:share|stock)\s+price\b",
    r"\bipo\b",
    r"\bnse\b",
    r"\bbse\b",
    r"\bhdfc\s+(?:bank|life|ergo)\b",
)

# Catch questions that name an HDFC fund outside the five-page corpus, e.g.
# "HDFC Unknown Fund". Known schemes are detected first, so aliases such as
# "HDFC Equity Fund" and "HDFC Mutual Fund" are not caught here.
_UNKNOWN_SCHEME_PATTERN = re.compile(
    r"\bhdfc\s+[a-z0-9][a-z0-9\s-]*?\b(?:fund|scheme)\b",
    re.IGNORECASE,
)

# Output check: imperative / advisory language that must never appear in an
# answer. Noun forms such as "recommendations" are allowed in refusal wording.
_ADVICE_OUTPUT_PATTERNS: tuple[str, ...] = (
    r"\byou\s+(?:should|must|need\s+to|ought\s+to)\b",
    r"\bi\s+(?:recommend|suggest|advise)\b",
    r"\bwe\s+(?:recommend|suggest|advise)\b",
    r"\b(?:buy|sell|hold)\s+(?:now|it|this|the\s+fund|these\s+units)\b",
    r"\binvest\s+in\b",
    r"\bgo\s+for\b",
    r"\bavoid\b",
    r"\bwill\s+(?:go\s+up|rise|fall|increase|decrease)\b",
    r"\bguarantee(?:d)?\b",
    r"\bgood\s+investment\b",
    r"\bbetter\s+(?:option|choice|fund)\b",
    r"\brecommend\b",
    r"\bsuggest\b",
)


@cache
def _phrase_pattern(patterns: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(patterns), re.IGNORECASE)


def is_advice_request(text: str) -> bool:
    return bool(text) and bool(_phrase_pattern(_ADVICE_PATTERNS).search(text))


def is_performance_request(text: str) -> bool:
    return bool(text) and bool(_phrase_pattern(_PERFORMANCE_PATTERNS).search(text))


def is_out_of_scope(text: str) -> bool:
    return bool(text) and bool(_phrase_pattern(_OUT_OF_SCOPE_PATTERNS).search(text))


def is_unknown_scheme(text: str) -> bool:
    """True when the question names an HDFC fund that is not in the corpus."""
    if not text or detect_scheme(text) is not None:
        return False
    return bool(_UNKNOWN_SCHEME_PATTERN.search(text))


def contains_advice_language(text: str) -> bool:
    """True when an answer contains imperative/advisory language."""
    return bool(text) and bool(_phrase_pattern(_ADVICE_OUTPUT_PATTERNS).search(text))


def screen_input(text: str) -> str | None:
    """First input guardrail that trips, in the PRD/architecture order.

    Returns `"pii" | "advice" | "performance" | "out_of_scope" | None`. The
    caller must never log the raw text when this returns `"pii"`.
    """
    from src.guardrails.pii import contains_pii

    if contains_pii(text):
        return "pii"
    if is_advice_request(text):
        return "advice"
    if is_performance_request(text):
        return "performance"
    if is_out_of_scope(text):
        return "out_of_scope"
    if is_unknown_scheme(text):
        return "out_of_scope"
    return None

