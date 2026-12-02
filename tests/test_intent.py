"""Stage 4 guardrail gates: deterministic intent + scheme detection."""

from __future__ import annotations

import pytest

from src.guardrails.intent import detect_intent, detect_scheme

# --------------------------------------------------------------------------- #
# Intent detection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is the expense ratio of HDFC Flexi Cap?", "expense_ratio"),
        ("What is the total expense ratio?", "expense_ratio"),
        ("Exit load of HDFC Mid Cap Fund?", "exit_load"),
        ("What are the redemption charges?", "exit_load"),
        ("Minimum SIP for HDFC Mid Cap Fund?", "minimum_sip"),
        ("What is the minimum investment amount?", "minimum_sip"),
        ("What is the ELSS lock-in period?", "elss_lock_in"),
        ("How long is the lock in period?", "elss_lock_in"),
        ("What is the riskometer classification?", "riskometer"),
        ("What risk level is HDFC Flexi Cap?", "riskometer"),
        ("What is the benchmark index?", "benchmark"),
        ("Which index does the fund track?", "benchmark"),
        ("How do I download my capital gain statement?", "statement_download"),
        ("Tell me about HDFC Mutual Fund", "amc_overview"),
        ("Who are the trustees of the AMC?", "amc_overview"),
        ("How many schemes does HDFC AMC offer?", "amc_overview"),
    ],
)
def test_detect_intent(query: str, expected: str) -> None:
    assert detect_intent(query) == expected


def test_fund_name_does_not_override_a_specific_intent() -> None:
    # "ELSS" must not turn an expense-ratio question into a lock-in question.
    assert detect_intent("Expense ratio of HDFC ELSS Tax Saver Fund?") == "expense_ratio"
    assert detect_intent("Minimum SIP for HDFC ELSS Tax Saver Fund?") == "minimum_sip"


def test_weak_elss_fallback_only_when_no_strong_intent() -> None:
    assert detect_intent("How long is ELSS locked?") == "elss_lock_in"


def test_off_topic_has_no_intent() -> None:
    assert detect_intent("Who is the Prime Minister of India?") is None
    assert detect_intent("") is None


# --------------------------------------------------------------------------- #
# Scheme detection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("HDFC Large Cap Fund Direct Growth", "HDFC Large Cap Fund Direct Growth"),
        ("expense ratio of HDFC Flexi Cap", "HDFC Flexi Cap Fund Direct Growth"),
        ("HDFC Equity Fund exit load", "HDFC Flexi Cap Fund Direct Growth"),
        ("ELSS tax saver lock-in", "HDFC ELSS Tax Saver Fund Direct Plan Growth"),
        ("HDFC Mid Cap Fund minimum SIP", "HDFC Mid Cap Fund Direct Growth"),
        ("HDFC AMC fund house", "HDFC Mutual Fund (AMC)"),
        ("About HDFC Mutual Fund", "HDFC Mutual Fund (AMC)"),
    ],
)
def test_detect_scheme(query: str, expected: str) -> None:
    assert detect_scheme(query) == expected


def test_longest_alias_wins() -> None:
    # "hdfc elss tax saver" must beat the shorter "elss".
    assert detect_scheme("What is the expense ratio of HDFC ELSS Tax Saver Fund?") == (
        "HDFC ELSS Tax Saver Fund Direct Plan Growth"
    )


def test_unknown_scheme_is_none() -> None:
    assert detect_scheme("Expense ratio of HDFC Unknown Fund") is None
    assert detect_scheme("Who is the Prime Minister of India?") is None


def test_scheme_detection_is_punctuation_insensitive() -> None:
    assert detect_scheme("HDFC Mid-Cap Fund?") == "HDFC Mid Cap Fund Direct Growth"
    assert detect_scheme("HDFC Flexi-Cap Fund!") == "HDFC Flexi Cap Fund Direct Growth"
