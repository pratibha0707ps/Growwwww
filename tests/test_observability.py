"""Phase 7 gates: request IDs, counters, per-stage latency, no request data."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.observability import Metrics, reset_metrics

client = TestClient(app)


def setup_function() -> None:
    reset_metrics()
    routes.reset_rate_limiter()


def test_request_id_is_generated_and_echoed() -> None:
    response = client.get("/api/info")

    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    assert len(request_id) == 12
    int(request_id, 16)


def test_safe_incoming_request_id_is_reused() -> None:
    response = client.get("/api/info", headers={"X-Request-ID": "demo-request-01"})

    assert response.headers["x-request-id"] == "demo-request-01"


def test_unsafe_incoming_request_id_is_replaced() -> None:
    response = client.get("/api/info", headers={"X-Request-ID": "bad id with spaces"})

    assert response.headers["x-request-id"] != "bad id with spaces"
    assert len(response.headers["x-request-id"]) == 12


def test_metrics_snapshot_tracks_counts_and_latency() -> None:
    metrics = Metrics()
    metrics.record(
        outcome="answer",
        reason=None,
        chunks=3,
        retrieval_ran=True,
        retrieval_ms=12.5,
        generation_ms=8.0,
        total_ms=22.5,
    )
    metrics.record(
        outcome="refusal",
        reason="advice",
        chunks=0,
        retrieval_ran=False,
        retrieval_ms=0.0,
        generation_ms=0.0,
        total_ms=1.0,
    )

    snapshot = metrics.snapshot()
    assert snapshot["requests_total"] == 2
    assert snapshot["answers_total"] == 1
    assert snapshot["refusals_total"] == 1
    assert snapshot["refusal_reasons"] == {"advice": 1}
    assert snapshot["retrieval_requests_total"] == 1
    assert snapshot["retrieval_hits_total"] == 3
    assert snapshot["retrieval_empty_total"] == 0
    assert snapshot["latency_ms"]["total"]["count"] == 2
    assert snapshot["latency_ms"]["total"]["avg_ms"] == 11.8
    assert snapshot["latency_ms"]["total"]["max_ms"] == 22.5
    assert snapshot["latency_ms"]["retrieval"]["count"] == 1
    assert snapshot["latency_ms"]["generation"]["count"] == 1


def test_chat_refusal_updates_metrics_without_request_text() -> None:
    response = client.post(
        "/api/chat",
        json={"message": "My PAN is ABCDE1234F. What is the expense ratio?"},
    )
    assert response.status_code == 200
    assert response.json()["reason"] == "pii"

    body = client.get("/api/metrics").json()
    snapshot = body["metrics"]
    assert body["service"] == "groww-mf-faq"
    assert snapshot["requests_total"] == 1
    assert snapshot["refusals_total"] == 1
    assert snapshot["refusal_reasons"] == {"pii": 1}
    assert snapshot["retrieval_requests_total"] == 0
    assert snapshot["latency_ms"]["total"]["count"] == 1
    serialized = json.dumps(snapshot)
    assert "ABCDE1234F" not in serialized
    assert "message" not in serialized
    assert "ip" not in snapshot
