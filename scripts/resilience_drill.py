#!/usr/bin/env python3
"""Phase 7 resilience drill.

Exercises the three degradations required by the implementation plan:

* Groq timeout -> deterministic extractive answer with a citation
* empty vector collection -> honest not-in-sources refusal with a citation
* stale manifest -> answers use the manifest date, not the wall clock

Usage:
    ./groww drill resilience
    python scripts/resilience_drill.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import numpy as np  # noqa: E402

from config.corpus import allowed_urls, page_by_scheme  # noqa: E402
from config.settings import Settings, get_settings  # noqa: E402
from src.manifest import last_updated_date  # noqa: E402
from src.models.schemas import RetrievalResult, RetrievedChunk  # noqa: E402
from src.stages.generator import generate  # noqa: E402
from src.stages.retriever import retrieve  # noqa: E402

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


def provider_timeout() -> dict[str, Any]:
    response = generate(
        QUERY,
        retrieval(),
        LAST_UPDATED,
        client=FakeClient([httpx.TimeoutException("simulated timeout")]),
        settings=SETTINGS,
    )
    ok = (
        response.type == "answer"
        and response.source_url == FLEXI_URL
        and "0.74%" in response.answer
        and response.last_updated == LAST_UPDATED
    )
    return {
        "scenario": "groq_timeout",
        "ok": ok,
        "type": response.type,
        "source_url": response.source_url,
        "answer": response.answer,
    }


def empty_collection() -> dict[str, Any]:
    result = retrieve(
        QUERY,
        embedder=StubEmbedder(),
        collection=EmptyCollection(),
        settings=SETTINGS,
    )
    response = generate(
        QUERY,
        result,
        LAST_UPDATED,
        client=FakeClient([valid_payload()]),
        settings=SETTINGS,
    )
    ok = (
        result.below_threshold
        and not result.chunks
        and response.type == "refusal"
        and response.reason == "not_in_sources"
        and response.source_url in allowed_urls()
    )
    return {
        "scenario": "empty_collection",
        "ok": ok,
        "below_threshold": result.below_threshold,
        "type": response.type,
        "reason": response.reason,
        "source_url": response.source_url,
    }


def stale_manifest() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        manifest = {
            "pages": [
                {
                    "url": FLEXI_URL,
                    "fetched_at": "2025-01-02T03:04:05Z",
                }
            ]
        }
        (Path(tmp) / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        settings = Settings(_env_file=None, data_dir=Path(tmp))  # type: ignore[call-arg]
        stale_date = last_updated_date(settings)
        response = generate(
            QUERY,
            retrieval(),
            stale_date,
            client=FakeClient([valid_payload()]),
            settings=settings,
        )
    ok = (
        stale_date == date(2025, 1, 2)
        and response.last_updated == date(2025, 1, 2)
        and response.source_url == FLEXI_URL
    )
    return {
        "scenario": "stale_manifest",
        "ok": ok,
        "manifest_date": stale_date.isoformat(),
        "answer_date": response.last_updated.isoformat(),
        "source_url": response.source_url,
    }


def main() -> int:
    out_dir = get_settings().data_dir / "drills"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for name, scenario in (
        ("groq_timeout", provider_timeout),
        ("empty_collection", empty_collection),
        ("stale_manifest", stale_manifest),
    ):
        try:
            results.append(scenario())
        except Exception:  # noqa: BLE001 - the drill reports the failure
            results.append(
                {
                    "scenario": name,
                    "ok": False,
                    "error": traceback.format_exc(),
                }
            )

    ok = all(item["ok"] for item in results)
    report_path = out_dir / "resilience.json"
    report_path.write_text(
        json.dumps({"ok": ok, "scenarios": results}, indent=2),
        encoding="utf-8",
    )

    print("Resilience drill:")
    for item in results:
        print(f"  [{'PASS' if item['ok'] else 'FAIL'}] {item['scenario']}")
    print(f"report: {report_path}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
