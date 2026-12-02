"""HTTP routes.

`/api/chat` is the only stateful-looking endpoint, and it is stateless: the
request is screened (PII → advice → performance → scope), then Stage 4 and
Stage 5 run, then the answer is validated once more before it leaves the
service. Logs never contain the raw message.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from config.corpus import load_corpus
from config.examples import EXAMPLE_QUESTIONS
from config.settings import Settings, get_settings
from src.guardrails.intent import detect_scheme, screen_input
from src.guardrails.pii import detect_pii
from src.guardrails.refusals import refusal_response
from src.manifest import page_last_updated
from src.models.schemas import DISCLAIMER, AnswerResponse, RetrievalResult
from src.observability import get_metrics

router = APIRouter(prefix="/api", tags=["meta"])
logger = logging.getLogger("groww.api")


# --------------------------------------------------------------------------- #
# Rate limiting (in-memory, per client IP; demo scale)
# --------------------------------------------------------------------------- #


class RateLimiter:
    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > self.window_seconds:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_limiter_lock = threading.Lock()
_limiter: RateLimiter | None = None


def get_limiter() -> RateLimiter:
    global _limiter
    with _limiter_lock:
        if _limiter is None:
            settings = get_settings()
            _limiter = RateLimiter(
                settings.rate_limit_per_minute,
                settings.rate_limit_window_seconds,
            )
        return _limiter


def reset_rate_limiter() -> None:
    """Test hook: drop the cached limiter."""
    global _limiter
    with _limiter_lock:
        _limiter = None


# --------------------------------------------------------------------------- #
# Injectable stages (tests override these dependencies)
# --------------------------------------------------------------------------- #


def get_retriever() -> Callable[..., RetrievalResult]:
    from src.stages.retriever import retrieve

    return retrieve


def get_llm_client() -> Any | None:
    """`None` lets Stage 5 construct its Groq client from settings."""
    return None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


def _manifest_path() -> Any:
    return get_settings().data_dir / "manifest.json"


def _last_ingest_at() -> str | None:
    """Newest `fetched_at` in the ingest manifest, ISO-8601. None before Phase 1."""
    path = _manifest_path()
    if not path.exists():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    entries = manifest.get("pages", manifest) if isinstance(manifest, dict) else manifest
    stamps: list[str] = []
    if isinstance(entries, list):
        stamps = [entry["fetched_at"] for entry in entries if entry.get("fetched_at")]

    if not stamps:
        return None
    return max(stamps, key=lambda value: datetime.fromisoformat(value.replace("Z", "+00:00")))


def _collection_info() -> tuple[str, int]:
    """Chroma is optional pre-Phase 3 — never let health checks fail because of it."""
    settings = get_settings()
    try:
        from src.store.chroma import current_collection_name, existing_count
    except ImportError:
        return settings.chroma_collection, 0

    name = current_collection_name(settings)
    try:
        return name, existing_count(name) or 0
    except Exception:  # noqa: BLE001 - unhealthy store must not break /health
        return name, 0


def _log(event: dict[str, Any]) -> None:
    event.setdefault("event", "chat")
    logger.info(json.dumps(event, default=str, sort_keys=True))


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _early_refusal(
    kind: str,
    request_id: str,
    started: float,
    *,
    last_updated: Any,
    message: str,
    pii_kind: str | None = None,
) -> AnswerResponse:
    response = refusal_response(
        kind,
        last_updated,
        scheme=detect_scheme(message),
    )
    total_ms = round((time.perf_counter() - started) * 1000, 1)
    get_metrics().record(
        outcome="refusal",
        reason=kind,
        chunks=0,
        retrieval_ran=False,
        retrieval_ms=0.0,
        generation_ms=0.0,
        total_ms=total_ms,
    )
    event: dict[str, Any] = {
        "request_id": request_id,
        "intent": None,
        "type": "refusal",
        "reason": kind,
        "ladder_step": "guardrail",
        "retrieval_hits": 0,
        "total_ms": total_ms,
        "source_url": response.source_url,
    }
    if pii_kind:
        event["pii_kind"] = pii_kind
    _log(event)
    return response


# --------------------------------------------------------------------------- #
# Metadata endpoints
# --------------------------------------------------------------------------- #


@router.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    corpus = load_corpus()
    collection, count = _collection_info()
    return {
        "status": "ok",
        "amc": corpus.amc,
        "corpus_pages": len(corpus.pages),
        "collection": collection,
        "collection_count": count,
        "last_ingest_at": _last_ingest_at(),
        "groq_model": settings.groq_model,
        "groq_model_verified": settings.groq_model_verified,
        "embedding_model": settings.embedding_model,
        "disclaimer": DISCLAIMER,
    }


@router.get("/sources")
def sources() -> dict[str, Any]:
    """The 5 allowlisted pages, each with its manifest date."""
    from src.manifest import last_updated_date

    settings = get_settings()
    dates = page_last_updated(settings)
    fallback = last_updated_date(settings)
    corpus = load_corpus()
    return {
        "sources": [
            {
                "slug": page.slug,
                "kind": page.kind,
                "title": page.title,
                "scheme": page.scheme,
                "url": page.url,
                "last_updated": dates.get(page.url, fallback).isoformat(),
            }
            for page in corpus.pages
        ]
    }


@router.get("/examples")
def examples() -> dict[str, Any]:
    return {"examples": list(EXAMPLE_QUESTIONS)}


@router.get("/metrics")
def metrics() -> dict[str, Any]:
    """Demo observability snapshot: counters + per-stage latency, no request data."""
    return {
        "service": "groww-mf-faq",
        "metrics": get_metrics().snapshot(),
    }


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #


@router.post("/chat", response_model=AnswerResponse)
def chat(
    payload: ChatRequest,
    request: Request,
    retrieve_fn: Annotated[Callable[..., RetrievalResult], Depends(get_retriever)],
    llm_client: Annotated[Any | None, Depends(get_llm_client)],
) -> AnswerResponse:
    from src.manifest import last_updated_date
    from src.stages.generator import generate, guard_response

    settings: Settings = get_settings()
    started = time.perf_counter()
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
    ip = _client_ip(request)

    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="message must not be blank")
    if len(message) > settings.max_input_chars:
        raise HTTPException(
            status_code=422,
            detail=f"message must be at most {settings.max_input_chars} characters",
        )
    if not get_limiter().allow(ip):
        raise HTTPException(status_code=429, detail="rate limit exceeded")

    last_updated = last_updated_date(settings)

    # Guardrail order: PII → advice → performance → scope. Only the matched
    # kind is logged; the raw message is never emitted.
    pii = detect_pii(message)
    guard_kind = "pii" if pii.found else screen_input(message)
    if guard_kind:
        response = _early_refusal(
            guard_kind,
            request_id,
            started,
            last_updated=last_updated,
            message=message,
            pii_kind=pii.matched_kind,
        )
        return guard_response(response, RetrievalResult())

    retrieval_started = time.perf_counter()
    retrieval = retrieve_fn(message, k=settings.top_k, settings=settings)
    retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000, 1)

    generation_started = time.perf_counter()
    response = generate(
        message,
        retrieval,
        last_updated,
        client=llm_client,
        settings=settings,
    )
    generation_ms = round((time.perf_counter() - generation_started) * 1000, 1)

    response = guard_response(response, retrieval)
    total_ms = round((time.perf_counter() - started) * 1000, 1)
    retrieval_hits = len(retrieval.chunks)
    get_metrics().record(
        outcome=response.type,
        reason=response.reason,
        chunks=retrieval_hits,
        retrieval_ran=True,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        total_ms=total_ms,
    )
    _log(
        {
            "request_id": request_id,
            "intent": response.intent,
            "type": response.type,
            "reason": response.reason,
            "ladder_step": retrieval.ladder_step,
            "retrieval_hits": retrieval_hits,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "total_ms": total_ms,
            "chunk_ids": [chunk.chunk_id for chunk in retrieval.chunks],
            "source_url": response.source_url,
        }
    )
    return response
