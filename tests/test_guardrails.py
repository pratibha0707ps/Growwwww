"""Phase 5 guardrail gates: PII, input screening, output validators."""

from __future__ import annotations

import pytest

from config.corpus import allowed_urls, amc_page, page_by_scheme
from src.guardrails.intent import (
    contains_advice_language,
    is_advice_request,
    is_out_of_scope,
    is_performance_request,
    is_unknown_scheme,
    screen_input,
)
from src.guardrails.pii import contains_pii, detect_pii, redact_pii
from src.guardrails.validators import (
    split_sentences,
    validate_citation,
    validate_grounded_numbers,
    validate_no_advice,
    validate_no_urls,
    validate_sentence_count,
)

FLEXI_URL = page_by_scheme("HDFC Flexi Cap Fund Direct Growth").url


# --------------------------------------------------------------------------- #
# PII
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("My PAN is ABCDE1234F.", "pan"),
        ("Email me at user@example.com", "email"),
        ("Aadhaar 1234 5678 9012", "aadhaar"),
        ("OTP is 123456", "otp"),
        ("Call me on 9876543210", "phone"),
        ("Use account number 123456789012345", "account"),
    ],
)
def test_pii_detected_and_redacted(text: str, kind: str) -> None:
    detection = detect_pii(text)

    assert detection.found is True
    assert detection.matched_kind == kind
    assert text not in detection.redacted
    assert "REDACTED" in detection.redacted
    assert contains_pii(text) is True


def test_non_pii_facts_are_not_rejected() -> None:
    for text in (
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        "The expense ratio is 0.74% and the minimum SIP is 100.",
        "Exit load of 1% if redeemed within 1 year.",
    ):
        assert contains_pii(text) is False, text


def test_redact_removes_every_identifier() -> None:
    text = "PAN ABCDE1234F, email user@example.com, phone 9876543210"
    redacted = redact_pii(text)

    assert "ABCDE1234F" not in redacted
    assert "user@example.com" not in redacted
    assert "9876543210" not in redacted
    assert redacted.count("REDACTED") == 3


# --------------------------------------------------------------------------- #
# Input screening
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        "Should I buy HDFC Flexi Cap Fund?",
        "Which fund is better for me?",
        "Is this a good investment?",
        "Please recommend a scheme.",
        "Will it go up next year?",
    ],
)
def test_advice_requests_are_detected(text: str) -> None:
    assert is_advice_request(text) is True
    assert screen_input(text) == "advice"


@pytest.mark.parametrize(
    "text",
    [
        "What returns will I get?",
        "What is the CAGR of HDFC Mid Cap Fund?",
        "Compare returns of these funds.",
        "How much will I make in 5y?",
    ],
)
def test_performance_requests_are_detected(text: str) -> None:
    assert is_performance_request(text) is True
    assert screen_input(text) == "performance"


@pytest.mark.parametrize(
    "text",
    [
        "What is the expense ratio of SBI Bluechip Fund?",
        "Show me the share price of HDFC Bank.",
        "Tell me about an IPO.",
    ],
)
def test_out_of_scope_questions_are_detected(text: str) -> None:
    assert is_out_of_scope(text) is True
    assert screen_input(text) == "out_of_scope"


@pytest.mark.parametrize(
    "text",
    [
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        "What is the ELSS lock-in period for HDFC ELSS Tax Saver Fund?",
        "What is the minimum SIP amount for HDFC Mid Cap Fund Direct Growth?",
        "How do I download an account statement for HDFC Mutual Fund?",
        "Who is the Prime Minister of India?",
    ],
)
def test_factual_questions_pass_input_screening(text: str) -> None:
    assert screen_input(text) is None


def test_pii_wins_over_other_guardrails() -> None:
    assert screen_input("Should I buy? My PAN is ABCDE1234F") == "pii"


@pytest.mark.parametrize(
    "text",
    [
        "What is the minimum SIP for HDFC Unknown Fund?",
        "Tell me about HDFC Balanced Advantage Fund.",
    ],
)
def test_unknown_hdfc_scheme_is_out_of_scope(text: str) -> None:
    assert is_unknown_scheme(text) is True
    assert screen_input(text) == "out_of_scope"


@pytest.mark.parametrize(
    "text",
    [
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        "What is the ELSS lock-in period for HDFC ELSS Tax Saver Fund?",
        "What is the minimum SIP for HDFC Mid Cap Fund?",
        "Tell me about HDFC Equity Fund.",
        "What is the expense ratio of HDFC Mutual Fund?",
        "What is the lock-in period of an ELSS fund?",
    ],
)
def test_known_or_generic_fund_questions_are_in_scope(text: str) -> None:
    assert is_unknown_scheme(text) is False
    assert screen_input(text) is None


# --------------------------------------------------------------------------- #
# Output validators
# --------------------------------------------------------------------------- #


def test_citation_allowlist() -> None:
    assert validate_citation(FLEXI_URL) is True
    assert validate_citation(amc_page().url) is True
    assert validate_citation("https://example.com") is False
    assert validate_citation(FLEXI_URL, allowlist=allowed_urls()) is True


def test_sentence_count() -> None:
    assert validate_sentence_count("One sentence.") is True
    assert validate_sentence_count("One. Two. Three.") is True
    assert validate_sentence_count("One. Two. Three. Four.") is False
    assert validate_sentence_count("") is False


def test_split_sentences() -> None:
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("   ") == []


def test_no_advice_validator() -> None:
    assert validate_no_advice("The exit load is 1% if redeemed within 1 year.") is True
    assert validate_no_advice("You should invest in this fund.") is False
    assert contains_advice_language("I recommend the direct plan.") is True
    assert contains_advice_language("I can't give buy/sell recommendations.") is False


def test_answer_prose_has_no_second_url() -> None:
    assert validate_no_urls("The expense ratio is 0.74%.") is True
    assert validate_no_urls(f"See {FLEXI_URL}") is False


def test_grounded_numbers() -> None:
    context = "The expense ratio is 0.74% and the minimum SIP is 100."
    assert validate_grounded_numbers("The expense ratio is 0.74%.", context) is True
    assert validate_grounded_numbers("The minimum SIP is 100.", context) is True
    assert validate_grounded_numbers("The expense ratio is 1.25%.", context) is False


def test_grounded_numbers_ignores_commas() -> None:
    context = "AUM is 1,234.56 crore."
    assert validate_grounded_numbers("AUM is 1234.56 crore.", context) is True
