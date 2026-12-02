"""Stage 2 (Chunking) gates."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.corpus import allowed_urls, load_corpus
from src.stages import chunker
from src.stages.chunker import PageSource

CORPUS = load_corpus()
SCHEME_URL = next(page.url for page in CORPUS.pages if page.kind == "scheme")
AMC_URL = next(page.url for page in CORPUS.pages if page.kind == "amc")
FETCHED = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


def scheme_facts(**overrides: Any) -> dict[str, Any]:
    facts = {
        "page_kind": "scheme",
        "scheme_name": "HDFC Flexi Cap Fund Direct Growth",
        "expense_ratio": 0.74,
        "base_expense_ratio": 0.56,
        "exit_load": "Exit load of 1% if redeemed within 1 year",
        "min_sip_investment": 100,
        "min_investment_amount": 100,
        "lock_in": None,
        "riskometer": "Very High",
        "benchmark": "NIFTY 500 Total Return Index",
        "nav": 2456.504,
        "nav_date": "2026-11-30",
        "aum": 110441.27,
        "fund_manager": "Test Manager",
        "intents_covered": [
            "expense_ratio",
            "exit_load",
            "minimum_sip",
            "riskometer",
            "benchmark",
        ],
    }
    facts.update(overrides)
    return facts


def make_page(**overrides: Any) -> PageSource:
    defaults: dict[str, Any] = {
        "slug": "hdfc-flexi-cap-direct-growth",
        "kind": "scheme",
        "title": "HDFC Flexi Cap Fund Direct Growth",
        "scheme": "HDFC Flexi Cap Fund Direct Growth",
        "url": SCHEME_URL,
        "fetched_at": FETCHED,
        "facts": scheme_facts(),
        "text": "Overview\nA flexi cap equity scheme.",
        "tables": [],
        "headings": [{"level": 2, "text": "Overview"}],
    }
    defaults.update(overrides)
    return PageSource(**defaults)


# --------------------------------------------------------------------------- #
# Provenance & shape
# --------------------------------------------------------------------------- #


def test_every_chunk_has_allowlisted_source_url() -> None:
    chunks = chunker.build_chunks([make_page()])
    assert chunks
    for chunk in chunks:
        assert chunk.source_url in allowed_urls()


def test_chunk_ids_are_unique() -> None:
    chunks = chunker.build_chunks([make_page(), make_page(slug="other", url=SCHEME_URL)])
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_text_is_prefixed() -> None:
    chunks = chunker.build_chunks([make_page()])
    for chunk in chunks:
        assert chunk.text.startswith("Scheme: HDFC Flexi Cap Fund Direct Growth\nSection: ")
        assert "\nText: " in chunk.text


def test_chunk_lengths_respect_limit() -> None:
    long_paragraph = "The scheme invests in equity instruments across sectors. " * 60
    page = make_page(text=f"Overview\n{long_paragraph}")
    chunks = chunker.build_chunks([page])

    assert chunks
    for chunk in chunks:
        assert len(chunk.text) <= chunker.MAX_CHUNK_CHARS
        body = chunk.text.split("\nText: ", 1)[1]
        assert len(body) <= chunker.MAX_CHUNK_CHARS


# --------------------------------------------------------------------------- #
# Facts become first-class chunks
# --------------------------------------------------------------------------- #


def test_each_fact_becomes_its_own_chunk_with_intent() -> None:
    chunks = chunker.build_chunks([make_page()])
    by_intent = {intent: chunk for chunk in chunks for intent in chunk.intent_tags}

    expense = by_intent["expense_ratio"]
    assert "0.74%" in expense.text
    assert expense.section == "Expense Ratio"

    assert "₹100" in by_intent["minimum_sip"].text
    assert "NIFTY 500 Total Return Index" in by_intent["benchmark"].text
    assert "Very High risk" in by_intent["riskometer"].text
    assert "1%" in by_intent["exit_load"].text


def test_elss_lock_in_chunk_uses_canonical_intent() -> None:
    page = make_page(facts=scheme_facts(lock_in="3 years"))
    chunks = chunker.build_chunks([page])

    lock = next(chunk for chunk in chunks if "elss_lock_in" in chunk.intent_tags)
    assert "lock-in period" in lock.text.lower()
    assert "3 years" in lock.text


def test_nil_exit_load_is_phrased_as_nil() -> None:
    page = make_page(facts=scheme_facts(exit_load="Nil"))
    chunks = chunker.build_chunks([page])
    exit_chunk = next(chunk for chunk in chunks if "exit_load" in chunk.intent_tags)
    assert "no exit load (Nil)" in exit_chunk.text


# --------------------------------------------------------------------------- #
# Tables: rows atomic, performance excluded
# --------------------------------------------------------------------------- #


def test_table_row_is_never_split() -> None:
    row = ["Exit load", "1% if redeemed within 1 year"]
    page = make_page(tables=[[["Parameter", "Value"], row]])
    chunks = chunker.build_chunks([page])

    table_chunks = [chunk for chunk in chunks if chunk.section == "Table Data"]
    assert len(table_chunks) == 1
    assert "Exit load" in table_chunks[0].text
    assert "1% if redeemed within 1 year" in table_chunks[0].text
    assert "exit_load" in table_chunks[0].intent_tags


def test_holdings_and_directory_tables_are_not_indexed() -> None:
    holdings = [
        ["Name", "Sector", "Instruments", "Assets"],
        ["ICICI Bank Ltd", "Financial", "Equity", "9.28%"],
        ["HDFC Bank Ltd", "Financial", "Equity", "5.79%"],
    ]
    directory = [
        ["Fund Name", "Category", "Risk", "NAV", "Expense Ratio"],
        ["HDFC Money Market Fund", "Debt", "Moderate", "6,378.59", "0.22"],
    ]
    page = make_page(tables=[holdings, directory])
    chunks = chunker.build_chunks([page])

    assert not any(chunk.section == "Table Data" for chunk in chunks)
    joined = "\n".join(chunk.text for chunk in chunks)
    assert "ICICI Bank Ltd" not in joined
    assert "HDFC Money Market Fund" not in joined


def test_misaligned_table_fragment_is_not_indexed() -> None:
    # Groww's merged-cell fragments yield rows that do not match the header width;
    # pairing them would invent wrong label->value facts.
    fragment = [
        ["Min Investment Amt", "₹100"],
        ["AUM", "₹799Cr"],
        ["Exit Load", "-"],
    ]
    page = make_page(tables=[fragment])
    chunks = chunker.build_chunks([page])

    assert not any(chunk.section == "Table Data" for chunk in chunks)
    assert "₹799Cr" not in "".join(chunk.text for chunk in chunks)


def test_performance_tables_are_excluded() -> None:
    performance_table = [
        ["Name", "3Y", "5Y", "10Y", "All"],
        ["Fund returns", "+14.0%", "+15.9%", "+14.2%", "+14.4%"],
    ]
    page = make_page(tables=[performance_table])
    chunks = chunker.build_chunks([page])

    assert not any("Fund returns" in chunk.text for chunk in chunks)


def test_performance_rows_inside_mixed_table_are_excluded() -> None:
    table = [
        ["Metric", "Value"],
        ["Exit load", "1% within 1 year"],
        ["3Y return", "14.0%"],
    ]
    page = make_page(tables=[table])
    chunks = chunker.build_chunks([page])

    joined = "\n".join(chunk.text for chunk in chunks)
    assert "1% within 1 year" in joined
    assert "14.0%" not in joined


# --------------------------------------------------------------------------- #
# Prose handling
# --------------------------------------------------------------------------- #


def test_prose_is_split_by_structure_with_overlap() -> None:
    text = (
        "Overview\n"
        + ("The scheme invests across large, mid and small cap companies. " * 12)
        + "\n\n"
        + ("It follows a diversified approach to portfolio construction. " * 12)
    )
    page = make_page(text=text, headings=[{"level": 2, "text": "Overview"}])
    chunks = chunker.build_chunks([page])
    assert len(chunks) >= 2


def test_boilerplate_paragraphs_are_dropped() -> None:
    text = (
        "Overview\n"
        "Download the app to invest. The scheme invests in equity. Start investing now."
    )
    page = make_page(text=text, headings=[{"level": 2, "text": "Overview"}])
    chunks = chunker.build_chunks([page])
    joined = "\n".join(chunk.text for chunk in chunks).lower()

    assert "download the app" not in joined
    assert "start investing" not in joined


def test_keyword_intent_tagging() -> None:
    assert "exit_load" in chunker.tag_intent("The exit load is 1% within one year")
    assert "statement_download" in chunker.tag_intent("How to download a capital gain statement")
    assert chunker.tag_intent("Nothing relevant here") == []


def test_intent_keywords_do_not_match_inside_words() -> None:
    # "Aster" must not look like "TER"; holdings rows must stay untagged.
    assert chunker.tag_intent("Name: Aster DM Healthcare Ltd; Assets: 0.75%.") == []


def test_elss_mention_alone_does_not_imply_lock_in() -> None:
    assert "elss_lock_in" not in chunker.tag_intent("HDFC ELSS Tax Saver Fund")
    assert "elss_lock_in" in chunker.tag_intent("The lock-in period is 3 years")


def test_table_soup_prose_is_not_indexed() -> None:
    soup = "Expense ratio\n" + "\n".join(
        f"| {name} | Financial | Equity | {pct}% |"
        for name, pct in (("ICICI Bank", "9.28"), ("HDFC Bank", "5.79"), ("Infosys", "4.1"))
    )
    page = make_page(text=soup, headings=[{"level": 2, "text": "Expense ratio"}])
    chunks = chunker.build_chunks([page])

    assert not any("ICICI Bank" in chunk.text for chunk in chunks)


# --------------------------------------------------------------------------- #
# AMC page
# --------------------------------------------------------------------------- #


def amc_page() -> PageSource:
    return make_page(
        slug="amc-overview",
        kind="amc",
        title="HDFC Mutual Fund — AMC overview",
        scheme="HDFC Mutual Fund (AMC)",
        url=AMC_URL,
        facts={
            "page_kind": "amc",
            "amc_name": "HDFC Mutual Fund",
            "key_information": {"fund_house": "HDFC Mutual Fund", "ceo": "Navneet Munot"},
            "about": [
                {
                    "title": "HDFC Mutual Fund",
                    "content": "HDFC AMC is a mutual fund house. " * 20,
                }
            ],
            "fund_count": 84,
            "funds": [],
            "intents_covered": ["amc_overview"],
        },
        text="Overview\nHDFC Mutual Fund is an asset management company.",
    )


def test_amc_page_produces_overview_chunks() -> None:
    chunks = chunker.build_chunks([amc_page()])
    tags = {intent for chunk in chunks for intent in chunk.intent_tags}

    assert "amc_overview" in tags
    assert any("84" in chunk.text for chunk in chunks)
    assert any("Navneet Munot" in chunk.text for chunk in chunks)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def test_write_and_read_roundtrip(tmp_path: Path) -> None:
    chunks = chunker.build_chunks([make_page()])
    path = tmp_path / "chunks.jsonl"
    chunker.write_chunks(chunks, path)

    restored = chunker.read_chunks(path)
    assert len(restored) == len(chunks)
    assert restored[0].model_dump() == chunks[0].model_dump()

    raw = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert raw["source_url"] in allowed_urls()


def test_missing_intents_reports_gap() -> None:
    chunks = chunker.build_chunks([make_page()])
    missing = chunker.missing_intents(chunks)

    # The corpus has no statement-download content — this must be visible, not hidden.
    assert "statement_download" in missing
    assert "expense_ratio" not in missing


# --------------------------------------------------------------------------- #
# Persistence gate
# --------------------------------------------------------------------------- #


def test_validate_accepts_a_real_build() -> None:
    chunks = chunker.build_chunks([make_page()])
    assert chunker.validate_chunks(chunks) == []


def test_validate_rejects_non_allowlisted_source_url() -> None:
    chunks = chunker.build_chunks([make_page()])
    rogue = chunks[0].model_copy(update={"source_url": "https://example.com/hdfc"})

    problems = chunker.validate_chunks([rogue])
    assert any("allowlist" in problem for problem in problems)


def test_validate_rejects_oversized_chunk() -> None:
    chunks = chunker.build_chunks([make_page()])
    oversized = chunks[0].model_copy(update={"text": "x" * (chunker.MAX_CHUNK_CHARS + 1)})

    problems = chunker.validate_chunks([oversized])
    assert any("chars" in problem for problem in problems)
