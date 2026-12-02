"""Phase 7 resilience gates: provider timeout, empty store, stale manifest."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from config.corpus import allowed_urls, page_by_scheme
from config.settings import Settings
from src.manifest import last_updated_date
from src.models.schemas import RetrievalResult, RetrievedChunk
from src.stages.generator import generate
from src.stages.retriever import retrieve

FLEXI_URL = page_by_scheme("HDFC Flexi Cap Fund Direct Growth").url
FETCHED = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
LAST_UPDATED = date(2026, 12, 1)
QUERY = "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?"
SETTINGS = Settings(_env_file=None)  # type: ignore[call-arg]


class FakeClient:
    def __init__(self, payloads: list[dict[str, Any] | Exception]) -> None:
        self.payloads = payloads
        self.calls = 0

    def complete(self, *, system: str, user: str, strict: bool = False) -> dict[str, Any]:
        payload = self.payloads[min(self.calls, len(self.payloads) - 1)]
        self.calls += 1
        if isinstance(payload, Exception):
            raise payload
        return payload


class EmptyCollection:
    def count(self) -> int:
        return 0

    def query(self, **_: Any) -> Any:
        raise AssertionError("an empty collection must not be queried")


class StubEmbedder:
    def encode_one(self, text: str) -> np.ndarray:
        return np.zeros(384, dtype=np.float32)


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
        score=0.92,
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


def test_groq_timeout_degrades_to_extractive_answer_with_citation() -> None:
    response = generate(
        QUERY,
        retrieval(),
        LAST_UPDATED,
        client=FakeClient([httpx.TimeoutException("simulated timeout")]),
        settings=SETTINGS,
    )

    assert response.type == "answer"
    assert response.source_url == FLEXI_URL
    assert "0.74%" in response.answer
    assert response.last_updated == LAST_UPDATED


def test_empty_collection_degrades_to_not_in_sources_with_citation() -> None:
    result = retrieve(
        QUERY,
        embedder=StubEmbedder(),
        collection=EmptyCollection(),
        settings=SETTINGS,
    )

    assert result.below_threshold is True
    assert result.chunks == []
    assert result.fallback_url in allowed_urls()

    response = generate(
        QUERY,
        result,
        LAST_UPDATED,
        client=FakeClient([valid_payload()]),
        settings=SETTINGS,
    )
    assert response.type == "refusal"
    assert response.reason == "not_in_sources"
    assert response.source_url in allowed_urls()


def test_stale_manifest_date_is_used_on_the_answer(tmp_path: Path) -> None:
    manifest = {
        "pages": [
            {
                "url": FLEXI_URL,
                "fetched_at": "2025-01-02T03:04:05Z",
            }
        ]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    settings = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]

    stale_date = last_updated_date(settings)
    response = generate(
        QUERY,
        retrieval(),
        stale_date,
        client=FakeClient([valid_payload()]),
        settings=settings,
    )

    assert stale_date == date(2025, 1, 2)
    assert response.last_updated == date(2025, 1, 2)
    assert response.source_url == FLEXI_URL
