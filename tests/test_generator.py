"""Stage 5 gates: validation, retry, extractive fallback, refusals, golden set."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from config.corpus import allowed_urls, amc_page, page_by_scheme
from config.settings import Settings
from src.guardrails.validators import (
    validate_citation,
    validate_grounded_numbers,
    validate_no_advice,
    validate_no_urls,
    validate_sentence_count,
)
from src.models.schemas import AnswerResponse, Chunk, RetrievalResult, RetrievedChunk
from src.stages.generator import generate, guard_response

FLEXI_URL = page_by_scheme("HDFC Flexi Cap Fund Direct Growth").url
AMC_URL = amc_page().url
FETCHED = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
LAST_UPDATED = date(2026, 12, 1)
CHUNK_TEXT = (
    "Scheme: HDFC Flexi Cap Fund Direct Growth\n"
    "Section: Expense Ratio\n"
    "Text: The expense ratio of HDFC Flexi Cap Fund Direct Growth is 0.74%."
)
GOLDEN_PATH = Path(__file__).parent / "golden" / "answer_golden.jsonl"
CHUNKS_PATH = Path(__file__).resolve().parents[1] / "storage" / "chunks" / "chunks.jsonl"


class FakeClient:
    def __init__(self, payloads: list[dict[str, Any] | Exception]) -> None:
        self.payloads = payloads
        self.calls: list[bool] = []

    def complete(self, *, system: str, user: str, strict: bool = False) -> dict[str, Any]:
        self.calls.append(strict)
        index = min(len(self.calls) - 1, len(self.payloads) - 1)
        payload = self.payloads[index]
        if isinstance(payload, Exception):
            raise payload
        return payload


def make_chunk(
    *,
    text: str = CHUNK_TEXT,
    scheme: str = "HDFC Flexi Cap Fund Direct Growth",
    source_url: str = FLEXI_URL,
    section: str = "Expense Ratio",
    intent_tags: list[str] | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="test#0000",
        scheme=scheme,
        section=section,
        intent_tags=intent_tags or ["expense_ratio"],
        text=text,
        source_url=source_url,
        page_title=scheme,
        fetched_at=FETCHED,
        content_hash="deadbeef",
        score=0.9,
    )


def make_retrieval(
    chunks: list[RetrievedChunk] | None = None,
    *,
    below_threshold: bool = False,
    intent: str | None = "expense_ratio",
    fallback_url: str | None = None,
) -> RetrievalResult:
    chunks = chunks or []
    return RetrievalResult(
        chunks=chunks,
        intent=intent,
        scheme=chunks[0].scheme if chunks else None,
        filter_used={"intent": intent, "scheme": chunks[0].scheme if chunks else None},
        ladder_step="intent+scheme" if chunks else "none",
        below_threshold=below_threshold,
        fallback_url=fallback_url or (chunks[0].source_url if chunks else AMC_URL),
    )


def valid_payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        "refused": False,
        "answer": "The expense ratio of HDFC Flexi Cap Fund Direct Growth is 0.74%.",
        "source_url": FLEXI_URL,
        "intent": "expense_ratio",
    }
    payload.update(overrides)
    return payload


SETTINGS = Settings(_env_file=None)  # type: ignore[call-arg]


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


def test_valid_model_answer_is_returned() -> None:
    client = FakeClient([valid_payload()])
    response = generate(
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert response.type == "answer"
    assert response.source_url == FLEXI_URL
    assert response.last_updated == LAST_UPDATED
    assert response.intent == "expense_ratio"
    assert response.disclaimer == "Facts-only. No investment advice."
    assert validate_sentence_count(response.answer)
    assert validate_no_urls(response.answer)
    assert client.calls == [False]


# --------------------------------------------------------------------------- #
# Validation → one retry → extractive fallback
# --------------------------------------------------------------------------- #


def test_too_many_sentences_retries_then_falls_back() -> None:
    bad = valid_payload(answer="One. Two. Three. Four.")
    client = FakeClient([bad, bad])
    response = generate(
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert client.calls == [False, True]
    assert response.type == "answer"
    assert response.answer == "The expense ratio of HDFC Flexi Cap Fund Direct Growth is 0.74%."
    assert response.source_url == FLEXI_URL


def test_ungrounded_number_retries_then_falls_back() -> None:
    bad = valid_payload(answer="The expense ratio of HDFC Flexi Cap Fund is 1.25%.")
    client = FakeClient([bad, bad])
    response = generate(
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert client.calls == [False, True]
    assert "1.25" not in response.answer
    assert validate_grounded_numbers(response.answer, CHUNK_TEXT)


def test_non_allowlisted_citation_falls_back() -> None:
    bad = valid_payload(source_url="https://example.com")
    client = FakeClient([bad, bad])
    response = generate(
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert response.source_url == FLEXI_URL
    assert validate_citation(response.source_url)


def test_citation_not_in_context_falls_back() -> None:
    other = page_by_scheme("HDFC Mid Cap Fund Direct Growth").url
    bad = valid_payload(source_url=other)
    client = FakeClient([bad, bad])
    response = generate(
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert response.source_url == FLEXI_URL


# --------------------------------------------------------------------------- #
# Provider failure
# --------------------------------------------------------------------------- #


def test_provider_failure_returns_extractive_fallback() -> None:
    client = FakeClient([RuntimeError("HTTP 500")])
    response = generate(
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert len(client.calls) == 1
    assert response.type == "answer"
    assert response.source_url == FLEXI_URL
    assert validate_citation(response.source_url)
    assert validate_sentence_count(response.answer)


def test_missing_provider_configuration_returns_extractive_fallback() -> None:
    response = generate(
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=None,
        settings=Settings(_env_file=None, groq_model="TBD"),  # type: ignore[call-arg]
    )

    assert response.type == "answer"
    assert response.source_url == FLEXI_URL


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #


def test_below_threshold_refuses_without_calling_llm() -> None:
    client = FakeClient([valid_payload()])
    retrieval = make_retrieval(
        below_threshold=True,
        intent=None,
        fallback_url=AMC_URL,
    )
    response = generate(
        "Who is the Prime Minister of India?",
        retrieval,
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert client.calls == []
    assert response.type == "refusal"
    assert response.reason == "not_in_sources"
    assert response.source_url == AMC_URL
    assert validate_sentence_count(response.answer)


def test_advice_query_refused_before_llm() -> None:
    client = FakeClient([valid_payload()])
    response = generate(
        "Should I buy HDFC Flexi Cap Fund Direct Growth?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert client.calls == []
    assert response.type == "refusal"
    assert response.reason == "advice"
    assert response.source_url == AMC_URL
    assert validate_no_advice(response.answer)


def test_performance_query_refused_and_links_scheme_page() -> None:
    client = FakeClient([valid_payload()])
    response = generate(
        "What returns will HDFC Flexi Cap Fund Direct Growth give?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert client.calls == []
    assert response.type == "refusal"
    assert response.reason == "performance"
    assert response.source_url == FLEXI_URL
    assert validate_no_urls(response.answer)


def test_pii_query_refused_without_echoing_the_value() -> None:
    client = FakeClient([valid_payload()])
    response = generate(
        "My PAN is ABCDE1234F, what is the expense ratio?",
        make_retrieval([make_chunk()]),
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert client.calls == []
    assert response.type == "refusal"
    assert response.reason == "pii"
    assert "ABCDE1234F" not in response.model_dump_json()
    assert response.source_url == AMC_URL


def test_unknown_scheme_refused_instead_of_answering_for_another_fund() -> None:
    client = FakeClient([valid_payload()])
    retrieval = RetrievalResult(
        chunks=[make_chunk()],
        intent="minimum_sip",
        scheme=None,
        filter_used={"intent": "minimum_sip", "scheme": None},
        ladder_step="intent",
        below_threshold=False,
        fallback_url=AMC_URL,
    )
    response = generate(
        "What is the minimum SIP for HDFC Unknown Fund?",
        retrieval,
        LAST_UPDATED,
        client=client,
        settings=SETTINGS,
    )

    assert client.calls == []
    assert response.type == "refusal"
    assert response.reason == "out_of_scope"
    assert response.source_url == AMC_URL


# --------------------------------------------------------------------------- #
# Route-level guard
# --------------------------------------------------------------------------- #


def test_guard_response_replaces_advice_answer() -> None:
    retrieval = make_retrieval([make_chunk()])
    bad = AnswerResponse(
        type="answer",
        answer="You should invest in this fund.",
        source_url=FLEXI_URL,
        source_title="HDFC Flexi Cap Fund Direct Growth",
        last_updated=LAST_UPDATED,
    )
    response = guard_response(bad, retrieval)

    assert response.answer != bad.answer
    assert response.source_url == FLEXI_URL
    assert validate_no_advice(response.answer)


# --------------------------------------------------------------------------- #
# Golden answer contract
# --------------------------------------------------------------------------- #


def _load_golden() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _chunks_by_id() -> dict[str, RetrievedChunk]:
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks artifact missing; run ./groww ingest")
    chunks: dict[str, RetrievedChunk] = {}
    for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        chunk = Chunk.model_validate(raw)
        chunks[chunk.chunk_id] = RetrievedChunk(**chunk.model_dump(), score=0.9)
    return chunks


@pytest.mark.parametrize("entry", _load_golden())
def test_golden_answer_contract(entry: dict[str, Any]) -> None:
    chunk = _chunks_by_id()[entry["chunk_id"]]
    retrieval = make_retrieval(
        [chunk],
        intent=entry["expected_intent"],
        fallback_url=chunk.source_url,
    )
    client = FakeClient(
        [
            valid_payload(
                answer=entry["answer"],
                source_url=chunk.source_url,
                intent=entry["expected_intent"],
            )
        ]
    )

    response = generate(entry["query"], retrieval, LAST_UPDATED, client=client, settings=SETTINGS)

    assert response.type == "answer"
    assert response.source_url in allowed_urls()
    assert response.source_url == chunk.source_url
    assert response.last_updated == LAST_UPDATED
    assert response.intent == entry["expected_intent"]
    assert validate_sentence_count(response.answer)
    assert validate_no_urls(response.answer)
    assert validate_no_advice(response.answer)
    assert validate_grounded_numbers(response.answer, chunk.text)
