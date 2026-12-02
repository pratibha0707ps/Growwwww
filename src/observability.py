"""In-process observability for the demo service.

Counters are intentionally cheap and dependency-free: one lock, monotonic
latencies, and a JSON snapshot exposed at `GET /api/metrics`. They reset on
restart and are per-process (uvicorn runs a single worker in this demo).

No request text, IP, or PII is stored here — outcomes and chunk counts only.
"""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class _Latency:
    count: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0

    def observe(self, value_ms: float) -> None:
        value = max(0.0, float(value_ms))
        self.count += 1
        self.total_ms += value
        self.max_ms = max(self.max_ms, value)

    def snapshot(self) -> dict[str, int | float]:
        average = self.total_ms / self.count if self.count else 0.0
        return {
            "count": self.count,
            "avg_ms": round(average, 1),
            "max_ms": round(self.max_ms, 1),
        }


@dataclass(slots=True)
class Metrics:
    requests_total: int = 0
    answers_total: int = 0
    refusals_total: int = 0
    retrieval_requests_total: int = 0
    retrieval_hits_total: int = 0
    retrieval_empty_total: int = 0
    refusal_reasons: Counter[str] = field(default_factory=Counter)
    _latency: dict[str, _Latency] = field(
        default_factory=lambda: {
            "retrieval": _Latency(),
            "generation": _Latency(),
            "total": _Latency(),
        }
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        *,
        outcome: str,
        reason: str | None,
        chunks: int,
        retrieval_ran: bool,
        retrieval_ms: float,
        generation_ms: float,
        total_ms: float,
    ) -> None:
        with self._lock:
            self.requests_total += 1
            if outcome == "answer":
                self.answers_total += 1
            else:
                self.refusals_total += 1
                self.refusal_reasons[reason or "unknown"] += 1

            if retrieval_ran:
                self.retrieval_requests_total += 1
                self.retrieval_hits_total += max(0, int(chunks))
                if chunks == 0:
                    self.retrieval_empty_total += 1
                self._latency["retrieval"].observe(retrieval_ms)
                self._latency["generation"].observe(generation_ms)

            self._latency["total"].observe(total_ms)

    def reset(self) -> None:
        with self._lock:
            self.requests_total = 0
            self.answers_total = 0
            self.refusals_total = 0
            self.retrieval_requests_total = 0
            self.retrieval_hits_total = 0
            self.retrieval_empty_total = 0
            self.refusal_reasons.clear()
            for latency in self._latency.values():
                latency.count = 0
                latency.total_ms = 0.0
                latency.max_ms = 0.0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requests_total": self.requests_total,
                "answers_total": self.answers_total,
                "refusals_total": self.refusals_total,
                "refusal_reasons": dict(sorted(self.refusal_reasons.items())),
                "retrieval_requests_total": self.retrieval_requests_total,
                "retrieval_hits_total": self.retrieval_hits_total,
                "retrieval_empty_total": self.retrieval_empty_total,
                "latency_ms": {
                    name: latency.snapshot() for name, latency in self._latency.items()
                },
            }


_metrics = Metrics()
_metrics_lock = threading.Lock()


def get_metrics() -> Metrics:
    return _metrics


def reset_metrics() -> None:
    """Test/drill hook: clear counters without replacing the singleton."""
    _metrics.reset()
