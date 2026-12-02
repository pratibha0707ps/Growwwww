"""Phase 5 API gates: guardrail order, response contract, metadata endpoints."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient

from config.corpus import allowed_urls, amc_page, page_by_scheme
from src.api import routes
from src.api.main import app
from src.manifest import last_updated_date
from src.models.schemas import RetrievalResult, RetrievedChunk

FLEXI_URL = page_by_scheme("HDFC Flexi Cap Fund Direct Growth").url
AMC_URL = amc_page().url
FETCHED = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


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


def chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="hdfc-flexi-cap-direct-growth#0000",
        scheme="HDFC Flexi Cap Fund Direct Growth",
        section="Expense Ratio",
        intent_tags=["expense_ratio"],
        text=(
            "Scheme: HDFC Flexi Cap Fund Direct Growth\n"
            "Section: Expense Ratio\n"
            "Text: The expense ratio of HDFC Flexi Cap Fund Direct Growth is 0.74%."
        ),
        source_url=FLEXI_URL,
        page_title="HDFC Flexi Cap Fund Direct Growth",
        fetched_at=FETCHED,
        content_hash="deadbeef",
        score=0.9,
    )


def retrieval() -> RetrievalResult:
    return RetrievalResult(
        chunks=[chunk()],
        intent="expense_ratio",
        scheme="HDFC Flexi Cap Fund Direct Growth",
        filter_used={"intent": "expense_ratio", "scheme": "HDFC Flexi Cap Fund Direct Growth"},
        ladder_step="intent+scheme",
        below_threshold=False,
        fallback_url=FLEXI_URL,
    )


def valid_payload() -> dict[str, Any]:
    return {
        "refused": False,
        "answer": "The expense ratio of HDFC Flexi Cap Fund Direct Growth is 0.74%.",
        "source_url": FLEXI_URL,
        "intent": "expense_ratio",
    }


@pytest.fixture
def api() -> Any:
    routes.reset_rate_limiter()
    calls: dict[str, Any] = {"retrieve": [], "llm": FakeClient([valid_payload()])}

    def fake_retrieve(query: str, k: int = 5, *, settings: Any = None) -> RetrievalResult:
        calls["retrieve"].append(query)
        return retrieval()

    app.dependency_overrides[routes.get_retriever] = lambda: fake_retrieve
    app.dependency_overrides[routes.get_llm_client] = lambda: calls["llm"]
    client = TestClient(app)
    try:
        yield client, calls
    finally:
        app.dependency_overrides.clear()
        routes.reset_rate_limiter()


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


def test_chat_returns_one_allowlisted_citation(api: Any) -> None:
    client, calls = api
    response = client.post(
        "/api/chat",
        json={"message": "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "answer"
    assert body["source_url"] == FLEXI_URL
    assert body["source_url"] in allowed_urls()
    assert body["last_updated"] == last_updated_date().isoformat()
    assert body["disclaimer"] == "Facts-only. No investment advice."
    assert body["intent"] == "expense_ratio"
    assert json.dumps(body).count("http") == 1
    assert calls["retrieve"]
    assert calls["llm"].calls == [False]


def test_provider_failure_still_returns_a_citation(api: Any) -> None:
    client, calls = api
    calls["llm"] = FakeClient([RuntimeError("HTTP 500")])
    app.dependency_overrides[routes.get_llm_client] = lambda: calls["llm"]
    response = client.post(
        "/api/chat",
        json={"message": "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "answer"
    assert body["source_url"] == FLEXI_URL


# --------------------------------------------------------------------------- #
# Guardrail order
# --------------------------------------------------------------------------- #


def test_advice_is_refused_before_retrieval(api: Any) -> None:
    client, calls = api
    response = client.post(
        "/api/chat",
        json={"message": "Should I buy HDFC Flexi Cap Fund Direct Growth?"},
    )

    body = response.json()
    assert body["type"] == "refusal"
    assert body["reason"] == "advice"
    assert body["source_url"] == AMC_URL
    assert calls["retrieve"] == []
    assert calls["llm"].calls == []


def test_performance_is_refused_and_links_scheme_page(api: Any) -> None:
    client, calls = api
    response = client.post(
        "/api/chat",
        json={"message": "What returns will HDFC Flexi Cap Fund Direct Growth give?"},
    )

    body = response.json()
    assert body["type"] == "refusal"
    assert body["reason"] == "performance"
    assert body["source_url"] == FLEXI_URL
    assert calls["retrieve"] == []
    assert calls["llm"].calls == []


def test_out_of_scope_is_refused_before_retrieval(api: Any) -> None:
    client, calls = api
    response = client.post(
        "/api/chat",
        json={"message": "What is the expense ratio of SBI Bluechip Fund?"},
    )

    body = response.json()
    assert body["type"] == "refusal"
    assert body["reason"] == "out_of_scope"
    assert body["source_url"] == AMC_URL
    assert calls["retrieve"] == []


def test_unknown_hdfc_scheme_is_refused_before_retrieval(api: Any) -> None:
    client, calls = api
    response = client.post(
        "/api/chat",
        json={"message": "What is the minimum SIP for HDFC Unknown Fund?"},
    )

    body = response.json()
    assert body["type"] == "refusal"
    assert body["reason"] == "out_of_scope"
    assert body["source_url"] == AMC_URL
    assert calls["retrieve"] == []


def test_pii_is_rejected_and_never_logged(api: Any, caplog: pytest.LogCaptureFixture) -> None:
    client, calls = api
    caplog.set_level(logging.INFO, logger="groww.api")
    response = client.post(
        "/api/chat",
        json={"message": "My PAN is ABCDE1234F. What is the expense ratio?"},
    )

    body = response.json()
    assert body["type"] == "refusal"
    assert body["reason"] == "pii"
    assert body["source_url"] == AMC_URL
    assert "ABCDE1234F" not in response.text
    assert "ABCDE1234F" not in caplog.text
    assert "pii_kind" in caplog.text
    assert calls["retrieve"] == []
    assert calls["llm"].calls == []


def test_off_topic_returns_not_in_sources(api: Any) -> None:
    client, calls = api

    def fake_retrieve(query: str, k: int = 5, *, settings: Any = None) -> RetrievalResult:
        return RetrievalResult(
            chunks=[],
            intent=None,
            scheme=None,
            ladder_step="semantic",
            below_threshold=True,
            fallback_url=AMC_URL,
        )

    app.dependency_overrides[routes.get_retriever] = lambda: fake_retrieve
    response = client.post("/api/chat", json={"message": "Who is the Prime Minister of India?"})

    body = response.json()
    assert body["type"] == "refusal"
    assert body["reason"] == "not_in_sources"
    assert body["source_url"] == AMC_URL
    assert calls["llm"].calls == []


# --------------------------------------------------------------------------- #
# Input limits
# --------------------------------------------------------------------------- #


def test_blank_message_is_rejected(api: Any) -> None:
    client, _ = api
    response = client.post("/api/chat", json={"message": "   "})

    assert response.status_code == 422


def test_message_over_cap_is_rejected(api: Any) -> None:
    client, _ = api
    response = client.post("/api/chat", json={"message": "x" * 501})

    assert response.status_code == 422


def test_rate_limit(api: Any) -> None:
    client, _ = api
    routes._limiter = routes.RateLimiter(limit=1, window_seconds=60)
    payload = {"message": "Should I buy HDFC Flexi Cap Fund?"}

    first = client.post("/api/chat", json=payload)
    second = client.post("/api/chat", json=payload)

    assert first.status_code == 200
    assert second.status_code == 429


# --------------------------------------------------------------------------- #
# Metadata endpoints
# --------------------------------------------------------------------------- #


def test_sources_endpoint_lists_five_pages(api: Any) -> None:
    client, _ = api
    response = client.get("/api/sources")

    body = response.json()
    assert response.status_code == 200
    assert len(body["sources"]) == 5
    assert {entry["url"] for entry in body["sources"]} == allowed_urls()
    for entry in body["sources"]:
        assert entry["last_updated"]
        assert entry["title"]


def test_examples_endpoint(api: Any) -> None:
    client, _ = api
    response = client.get("/api/examples")

    body = response.json()
    assert response.status_code == 200
    assert len(body["examples"]) == 3
    assert all(isinstance(item, str) for item in body["examples"])
