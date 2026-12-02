"""Stage 4 gates: filtered retrieval, fallback ladder, dedupe/diversity, golden set."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from config.corpus import load_corpus, page_by_scheme
from config.settings import EMBEDDING_DIM, Settings, get_settings
from src.models.schemas import Chunk, RetrievedChunk
from src.stages.retriever import (
    MAX_CHUNKS_PER_SOURCE,
    _Candidate,
    fallback_url,
    retrieve,
    select_chunks,
)

pytest.importorskip("chromadb")

from src.store import chroma  # noqa: E402

FETCHED = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
GOLDEN_PATH = Path(__file__).parent / "golden" / "retrieval_golden.jsonl"

SCHEME_INTENTS = (
    "expense_ratio",
    "exit_load",
    "minimum_sip",
    "elss_lock_in",
    "riskometer",
    "benchmark",
)

KEYWORD_DIMS = {
    "expense": 0,
    "exit": 1,
    "sip": 2,
    "lock": 3,
    "risk": 4,
    "benchmark": 5,
    "statement": 6,
    "amc": 10,
}
DEFAULT_DIM = 200


class KeywordEmbedder:
    """Deterministic one-hot-ish embedder for unit tests (no model download)."""

    def encode_one(self, text: str) -> np.ndarray:
        lowered = text.lower()
        vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for keyword, dim in KEYWORD_DIMS.items():
            if keyword in lowered:
                vector[dim] += 1.0
        if not vector.any():
            vector[DEFAULT_DIM] = 1.0
        norm = float(np.linalg.norm(vector)) or 1.0
        return vector / norm


def _embedder() -> KeywordEmbedder:
    return KeywordEmbedder()


def _build_chunks() -> list[tuple[Any, np.ndarray]]:
    """Two chunks per intent per scheme, so per-source capping is testable."""
    model = _embedder()
    now = FETCHED
    chunks: list[tuple[Any, np.ndarray]] = []

    for page in load_corpus().pages:
        if page.kind == "amc":
            for index in range(6):
                market = f"Scheme: {page.scheme}\nSection: AMC Profile\nText: amc fact {index}"
                chunk = Chunk(
                    chunk_id=f"{page.slug}#{index:04d}",
                    scheme=page.scheme,
                    section="AMC Profile",
                    intent_tags=["amc_overview"],
                    text=market,
                    source_url=page.url,
                    page_title=page.title,
                    fetched_at=now,
                    content_hash=f"{page.slug}-{index}",
                )
                chunks.append((chunk, model.encode_one(market)))
            continue

        for intent in SCHEME_INTENTS:
            for index in range(2):
                text = (
                    f"Scheme: {page.scheme}\nSection: {intent}\n"
                    f"Text: {intent.replace('_', ' ')} fact {index}"
                )
                chunk = Chunk(
                    chunk_id=f"{page.slug}#{intent}-{index}",
                    scheme=page.scheme,
                    section=intent,
                    intent_tags=[intent],
                    text=text,
                    source_url=page.url,
                    page_title=page.title,
                    fetched_at=now,
                    content_hash=f"{page.slug}-{intent}-{index}",
                )
                chunks.append((chunk, model.encode_one(text)))
    return chunks


@pytest.fixture()
def store(tmp_path: Path) -> tuple[Any, Settings]:
    settings = Settings(data_dir=tmp_path, chroma_dir=tmp_path / "chroma")
    client = chroma.get_client(settings.chroma_dir)
    collection = chroma.get_collection("retrieval_test", fresh=True, client=client)
    pairs = _build_chunks()
    chunks = [pair[0] for pair in pairs]
    vectors = np.stack([pair[1] for pair in pairs])
    chroma.upsert_chunks(collection, chunks, vectors)
    return collection, settings


# --------------------------------------------------------------------------- #
# Ladder
# --------------------------------------------------------------------------- #


def test_intent_plus_scheme_filters_both(store: tuple[Any, Settings]) -> None:
    collection, settings = store
    result = retrieve(
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        embedder=_embedder(),
        collection=collection,
        settings=settings,
    )

    assert result.intent == "expense_ratio"
    assert result.scheme == "HDFC Flexi Cap Fund Direct Growth"
    assert result.ladder_step == "intent+scheme"
    assert result.filter_used == {
        "intent": "expense_ratio",
        "scheme": "HDFC Flexi Cap Fund Direct Growth",
    }
    assert result.chunks
    assert all(chunk.scheme == result.scheme for chunk in result.chunks)
    assert all("expense_ratio" in chunk.intent_tags for chunk in result.chunks)
    assert result.below_threshold is False


def test_unknown_scheme_drops_to_intent_only(store: tuple[Any, Settings]) -> None:
    collection, settings = store
    result = retrieve(
        "Expense ratio of HDFC Unknown Fund",
        embedder=_embedder(),
        collection=collection,
        settings=settings,
    )

    assert result.scheme is None
    assert result.ladder_step == "intent"
    assert result.filter_used == {"intent": "expense_ratio", "scheme": None}
    assert result.chunks
    assert all("expense_ratio" in chunk.intent_tags for chunk in result.chunks)


def test_elss_lockin_never_ranks_a_large_cap_chunk_first(store: tuple[Any, Settings]) -> None:
    collection, settings = store
    result = retrieve(
        "What is the ELSS lock-in period for HDFC ELSS Tax Saver Fund?",
        embedder=_embedder(),
        collection=collection,
        settings=settings,
    )

    assert result.scheme == "HDFC ELSS Tax Saver Fund Direct Plan Growth"
    assert result.chunks
    assert result.chunks[0].scheme == "HDFC ELSS Tax Saver Fund Direct Plan Growth"
    assert result.chunks[0].scheme != "HDFC Large Cap Fund Direct Growth"


def test_missing_intent_drops_to_scheme_only(store: tuple[Any, Settings]) -> None:
    collection, settings = store
    result = retrieve(
        "Details about HDFC Flexi Cap Fund Direct Growth",
        embedder=_embedder(),
        collection=collection,
        settings=settings,
    )

    assert result.intent is None
    assert result.ladder_step == "scheme"
    assert result.filter_used == {"intent": None, "scheme": "HDFC Flexi Cap Fund Direct Growth"}
    assert result.chunks
    assert all(chunk.scheme == "HDFC Flexi Cap Fund Direct Growth" for chunk in result.chunks)


def test_off_topic_falls_to_semantic_and_below_threshold(store: tuple[Any, Settings]) -> None:
    collection, settings = store
    result = retrieve(
        "Who is the Prime Minister of India?",
        embedder=_embedder(),
        collection=collection,
        settings=settings,
    )

    assert result.intent is None
    assert result.scheme is None
    assert result.ladder_step == "semantic"
    assert result.below_threshold is True


def test_unsupported_intent_stops_before_scheme_fallback(store: tuple[Any, Settings]) -> None:
    collection, settings = store
    result = retrieve(
        "How do I download an account statement for HDFC Mutual Fund?",
        embedder=_embedder(),
        collection=collection,
        settings=settings,
    )

    assert result.intent == "statement_download"
    assert result.ladder_step == "none"
    assert result.chunks == []
    assert result.below_threshold is True
    assert result.fallback_url == page_by_scheme("HDFC Mutual Fund (AMC)").url


# --------------------------------------------------------------------------- #
# Dedupe / source cap / diversity
# --------------------------------------------------------------------------- #


def test_max_two_chunks_per_source_and_unique_ids(store: tuple[Any, Settings]) -> None:
    collection, settings = store
    result = retrieve(
        "minimum sip",
        embedder=_embedder(),
        collection=collection,
        settings=settings,
    )

    assert result.ladder_step == "intent"
    assert len(result.chunks) == 5
    assert len({chunk.chunk_id for chunk in result.chunks}) == len(result.chunks)

    per_source: dict[str, int] = {}
    for chunk in result.chunks:
        per_source[chunk.source_url] = per_source.get(chunk.source_url, 0) + 1
    assert max(per_source.values()) <= MAX_CHUNKS_PER_SOURCE


def _candidate(section: str, score: float, dim: int, source: str) -> _Candidate:
    chunk = RetrievedChunk(
        chunk_id=f"{section}-{dim}",
        scheme="HDFC Flexi Cap Fund Direct Growth",
        section=section,
        intent_tags=["expense_ratio"],
        text=f"Scheme: X\nSection: {section}\nText: fact",
        source_url=source,
        page_title="HDFC Flexi Cap Fund Direct Growth",
        fetched_at=FETCHED,
        content_hash=f"hash-{section}-{dim}",
        score=score,
    )
    vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vector[dim] = 1.0
    return _Candidate(chunk=chunk, vector=vector)


def test_diversity_pass_prefers_a_new_section() -> None:
    url = "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"
    repeated = [_candidate("Expense Ratio", 0.95 - i * 0.01, i, url) for i in range(4)]
    other = _candidate("Exit Load", 0.90, 50, url)  # different source would be ideal
    other_url = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    other.chunk.source_url = other_url

    selected = select_chunks([*repeated, other], k=2)

    assert [candidate.chunk.section for candidate in selected] == [
        "Expense Ratio",
        "Exit Load",
    ]


# --------------------------------------------------------------------------- #
# Fallback URL
# --------------------------------------------------------------------------- #


def test_fallback_url_prefers_scheme_then_intent_then_amc() -> None:
    assert fallback_url(intent="exit_load", scheme="HDFC Mid Cap Fund Direct Growth").endswith(
        "/hdfc-mid-cap-fund-direct-growth"
    )
    assert fallback_url(intent="elss_lock_in", scheme=None).endswith(
        "/hdfc-elss-tax-saver-fund-direct-plan-growth"
    )
    assert fallback_url(intent=None, scheme=None).endswith("/amc/hdfc-mutual-funds")
    assert fallback_url(intent="statement_download", scheme=None).endswith(
        "/amc/hdfc-mutual-funds"
    )


# --------------------------------------------------------------------------- #
# Golden set (real model + real promoted collection)
# --------------------------------------------------------------------------- #


def _golden_entries() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _real_retrieval_context() -> tuple[Any, Any, Settings]:
    try:
        from src.stages.embedder import Embedder
    except Exception as exc:  # pragma: no cover - depends on optional install
        pytest.skip(f"sentence-transformers unavailable: {exc}")

    settings = get_settings()
    name = chroma.current_collection_name(settings)
    if not chroma.existing_count(name):
        pytest.skip(f"collection {name} is empty; run ./groww ingest first")

    try:
        embedder = Embedder()
    except Exception as exc:  # pragma: no cover - offline without model cache
        pytest.skip(f"embedding model unavailable: {exc}")

    return embedder, chroma.get_collection(name), settings


def test_golden_retrieval_set() -> None:
    embedder, collection, settings = _real_retrieval_context()
    entries = _golden_entries()
    assert len(entries) >= 20

    checked = 0
    correct = 0
    misses: list[str] = []

    for entry in entries:
        query = entry["query"]
        result = retrieve(
            query,
            k=5,
            embedder=embedder,
            collection=collection,
            settings=settings,
        )

        expected_intent = entry.get("expected_intent")
        assert result.intent == expected_intent, (
            f"intent mismatch for {query!r}: {result.intent!r} != {expected_intent!r}"
        )

        if entry.get("expect_no_chunks"):
            assert result.chunks == [], f"unexpected chunks for {query!r}"
            assert result.below_threshold is True
            assert result.fallback_url is not None
            continue

        expected_scheme = entry.get("expected_scheme")
        if not expected_scheme:
            continue
        checked += 1
        top_two = {chunk.scheme for chunk in result.chunks[:2]}
        if expected_scheme in top_two:
            correct += 1
        else:
            misses.append(f"{query!r} -> {sorted(top_two)}")

    assert checked >= 20
    assert correct / checked >= 0.90, f"scheme retrieval below 90%: {misses}"
