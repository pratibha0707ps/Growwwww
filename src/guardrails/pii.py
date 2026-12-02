"""PII detection + redaction (Phase 5, first guardrail).

The raw match must never be logged. Callers receive only `matched_kind` and a
redacted copy; the API logs the kind, never the text.

Order matters:
  * Aadhaar / account / PAN are redacted before phone, so a phone pattern cannot
    match a 10-digit slice of a longer identifier.
  * OTP is keyword-bound (`OTP is 123456`) to avoid rejecting ordinary amounts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

REDACTION = "[REDACTED:{kind}]"

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "email",
        re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    ),
    (
        "pan",
        re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])", re.IGNORECASE),
    ),
    (
        "aadhaar",
        re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"),
    ),
    (
        "account",
        re.compile(
            r"(?i)\baccount\s*(?:number|no\.?)?\s*(?:is|:|-)?\s*(\d{9,18})\b"
        ),
    ),
    (
        "otp",
        re.compile(
            r"(?i)\b(?:otp|one[-\s]?time\s+password|verification\s+code)\b"
            r"\s*(?:is|:|-)?\s*(\d{4,8})\b"
        ),
    ),
    (
        "phone",
        re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"),
    ),
)


@dataclass(frozen=True, slots=True)
class PIIDetection:
    matched_kind: str | None
    redacted: str

    @property
    def found(self) -> bool:
        return self.matched_kind is not None


def detect_pii(text: str) -> PIIDetection:
    """Return the first matched PII kind plus a fully redacted copy of `text`."""
    redacted = text
    matched_kind: str | None = None

    for kind, pattern in _PATTERNS:
        def _replace(match: re.Match[str], _kind: str = kind) -> str:
            nonlocal matched_kind
            if matched_kind is None:
                matched_kind = _kind
            return REDACTION.format(kind=_kind.upper())

        redacted = pattern.sub(_replace, redacted)

    return PIIDetection(matched_kind=matched_kind, redacted=redacted)


def redact_pii(text: str) -> str:
    return detect_pii(text).redacted


def contains_pii(text: str) -> bool:
    return detect_pii(text).found
