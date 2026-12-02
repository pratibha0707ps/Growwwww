"""STAGE 4 — Retrieval.

Query → deterministic intent/scheme detection → metadata-filtered Chroma search
with a documented fallback ladder → deduped, diversified top-k chunks.

Ladder (first step that yields candidates wins):

    1. intent + scheme   both metadata filters
    2. intent            scheme dropped
    3. scheme            intent dropped
    4. semantic          no metadata filters

`statement_download` has no source content in the five-page corpus. When that
intent is detected and the intent-filtered steps come back empty, retrieval
stops early and lets Stage 5 refuse honestly with the AMC overview link instead
of sliding to unrelated chunks.

Input:  storage/chroma/<current_collection> + one embedded query
Output: RetrievalResult (chunks, intent, scheme, filter_used, ladder_step,
        below_threshold, fallback_url)

CLI:
    ./groww ask "Exit load of HDFC Mid Cap Fund Direct Growth?"
    python -m src.stages.retriever --query "..." --k 5
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from config.corpus import amc_page, page_by_scheme, page_by_slug, require_allowed
from config.settings import Settings, get_settings
from src.guardrails.intent import detect_intent, detect_scheme, intent_page_slug
from src.models.schemas import Chunk, RetrievalResult, RetrievedChunk

# Candidates fetched per query before post-filtering / diversification. The
# corpus is 59 chunks, so 200 is effectively exhaustive for intent-only and
# semantic steps while staying small enough to be cheap.
FETCH_K = 200
MAX_CHUNKS_PER_SOURCE = 2
DIVERSITY_LAMBDA = 0.75
SECTION_PENALTY = 0.05
NEAR_DUPLICATE_SIMILARITY = 0.90
UNSUPPORTED_INTENTS = frozenset({"statement_download"})


class RetrievalError(RuntimeError):
    """The store/model contract was violated during retrieval."""


@dataclass(slots=True)
class _Candidate:
    chunk: RetrievedChunk
    vector: np.ndarray


# --------------------------------------------------------------------------- #
# Fallback URL (metadata-driven, never a hardcoded URL)
# --------------------------------------------------------------------------- #


def fallback_url(*, intent: str | None, scheme: str | None) -> str:
    """The educational link Stage 5 attaches when the corpus cannot answer.

    Scheme wins; otherwise the intent's owning page; otherwise AMC overview.
    Every returned URL comes from `config/corpus.yaml`.
    """
    if scheme:
        page = page_by_scheme(scheme)
        if page is not None:
            return require_allowed(page.url)

    slug = intent_page_slug(intent or "")
    if slug:
        page = page_by_slug(slug)
        if page is not None:
            return require_allowed(page.url)

    return require_allowed(amc_page().url)


# --------------------------------------------------------------------------- #
# Chroma → candidate conversion
# --------------------------------------------------------------------------- #


def _chunk_from_metadata(chunk_id: str, text: str, meta: dict[str, Any]) -> Chunk:
    tags = [tag for tag in str(meta.get("intent_tags", "")).split(",") if tag]
    return Chunk(
        chunk_id=meta.get("chunk_id") or chunk_id,
        scheme=str(meta.get("scheme", "")),
        section=str(meta.get("section", "")),
        intent_tags=tags,
        text=text,
        source_url=require_allowed(str(meta.get("source_url", ""))),
        page_title=str(meta.get("page_title", "")),
        fetched_at=datetime.fromisoformat(str(meta.get("fetched_at"))),
        content_hash=str(meta.get("content_hash", "")),
    )


def _candidates_from_query(result: dict[str, Any]) -> list[_Candidate]:
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    embeddings = (result.get("embeddings") or [[]])[0]

    candidates: list[_Candidate] = []
    for index, chunk_id in enumerate(ids):
        meta = metadatas[index] or {}
        vector = np.asarray(embeddings[index], dtype=np.float32)
        distance = float(distances[index])
        chunk = _chunk_from_metadata(chunk_id, documents[index], meta)
        candidates.append(
            _Candidate(
                chunk=RetrievedChunk(
                    **chunk.model_dump(),
                    score=float(np.clip(1.0 - distance, 0.0, 1.0)),
                ),
                vector=vector,
            )
        )
    return candidates


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


# --------------------------------------------------------------------------- #
# Dedupe / diversity
# --------------------------------------------------------------------------- #


def _dedupe(candidates: list[_Candidate]) -> list[_Candidate]:
    """Keep one candidate per chunk_id, then one per identical content hash."""
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    unique: list[_Candidate] = []
    for candidate in candidates:
        chunk = candidate.chunk
        if chunk.chunk_id in seen_ids or chunk.content_hash in seen_hashes:
            continue
        seen_ids.add(chunk.chunk_id)
        seen_hashes.add(chunk.content_hash)
        unique.append(candidate)
    return unique


def _needs_diversity(candidates: list[_Candidate]) -> bool:
    """True when sections repeat or two chunks are near-duplicates."""
    sections = [candidate.chunk.section for candidate in candidates]
    if len(sections) != len(set(sections)):
        return True
    for i, left in enumerate(candidates):
        for right in candidates[i + 1 :]:
            if _cosine(left.vector, right.vector) >= NEAR_DUPLICATE_SIMILARITY:
                return True
    return False


def _source_counts(selected: list[_Candidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for candidate in selected:
        url = candidate.chunk.source_url
        counts[url] = counts.get(url, 0) + 1
    return counts


def _cap_per_source(candidates: list[_Candidate], k: int) -> list[_Candidate]:
    selected: list[_Candidate] = []
    for candidate in candidates:
        if len(selected) >= k:
            break
        url = candidate.chunk.source_url
        if _source_counts(selected).get(url, 0) >= MAX_CHUNKS_PER_SOURCE:
            continue
        selected.append(candidate)
    return selected


def select_chunks(candidates: list[_Candidate], *, k: int) -> list[_Candidate]:
    """Rank by similarity, then apply a small MMR pass when sections repeat.

    Relevance in the MMR objective is the cosine score already returned by
    Chroma (`RetrievedChunk.score`); redundancy is measured between candidates.
    """
    ordered = _dedupe(candidates)
    ordered.sort(key=lambda candidate: candidate.chunk.score, reverse=True)

    if not _needs_diversity(ordered):
        return _cap_per_source(ordered, k)

    selected: list[_Candidate] = []
    remaining = list(ordered)
    while remaining and len(selected) < k:
        counts = _source_counts(selected)
        best_index: int | None = None
        best_value = float("-inf")
        for index, candidate in enumerate(remaining):
            if counts.get(candidate.chunk.source_url, 0) >= MAX_CHUNKS_PER_SOURCE:
                continue
            redundancy = max(
                (_cosine(candidate.vector, chosen.vector) for chosen in selected),
                default=0.0,
            )
            repeated_section = any(
                chosen.chunk.section == candidate.chunk.section for chosen in selected
            )
            value = (
                DIVERSITY_LAMBDA * candidate.chunk.score
                - (1.0 - DIVERSITY_LAMBDA) * redundancy
                - (SECTION_PENALTY if repeated_section else 0.0)
            )
            if value > best_value:
                best_value = value
                best_index = index
        if best_index is None:
            break
        selected.append(remaining.pop(best_index))
    return selected


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


def _load_collection(settings: Settings) -> Any | None:
    from src.store import chroma

    name = chroma.current_collection_name(settings)
    client = chroma.get_client(settings.chroma_dir)
    if not chroma.existing_count(name, client=client):
        return None
    return chroma.get_collection(name, client=client)


def _query_collection(
    collection: Any,
    vector: np.ndarray,
    *,
    where: dict[str, Any] | None,
    limit: int,
) -> list[_Candidate]:
    try:
        result = collection.query(
            query_embeddings=[vector.tolist()],
            n_results=limit,
            where=where,
            include=["metadatas", "documents", "distances", "embeddings"],
        )
    except Exception as exc:  # noqa: BLE001 - surface a stable error type
        raise RetrievalError(f"Chroma query failed: {exc}") from exc
    return _candidates_from_query(result)


def retrieve(
    query: str,
    k: int = 5,
    *,
    embedder: Any | None = None,
    collection: Any | None = None,
    settings: Settings | None = None,
) -> RetrievalResult:
    """Retrieve the best factual chunks for `query`.

    Optional `embedder` / `collection` arguments exist for tests; production
    callers use the defaults (pinned model + promoted collection).
    """
    settings = settings or get_settings()
    query = (query or "").strip()[: settings.max_input_chars]
    k = max(1, k)

    intent = detect_intent(query)
    scheme = detect_scheme(query)
    result = RetrievalResult(
        intent=intent,
        scheme=scheme,
        fallback_url=fallback_url(intent=intent, scheme=scheme),
    )

    if not query:
        result.below_threshold = True
        return result

    if collection is None:
        collection = _load_collection(settings)
    if collection is None:
        result.below_threshold = True
        return result

    if embedder is None:
        from src.stages.embedder import Embedder

        embedder = Embedder()
    query_vector = np.asarray(embedder.encode_one(query), dtype=np.float32)

    total = int(collection.count())
    if total == 0:
        result.below_threshold = True
        return result
    limit = min(total, max(FETCH_K, k * 10))

    ladder: tuple[tuple[str, bool, bool], ...] = (
        ("intent+scheme", True, True),
        ("intent", True, False),
        ("scheme", False, True),
        ("semantic", False, False),
    )

    for step, use_intent, use_scheme in ladder:
        if use_intent and intent is None:
            continue
        if use_scheme and scheme is None:
            continue
        # Never slide past the intent step for an intent the corpus cannot
        # answer; that would return unrelated scheme/AMC prose.
        if not use_intent and intent in UNSUPPORTED_INTENTS:
            break

        where = {"scheme": scheme} if use_scheme and scheme else None
        candidates = _query_collection(collection, query_vector, where=where, limit=limit)
        if use_intent and intent is not None:
            candidates = [
                candidate
                for candidate in candidates
                if intent in candidate.chunk.intent_tags
            ]
        if not candidates:
            continue

        result.chunks = [
            candidate.chunk
            for candidate in select_chunks(candidates, k=k)
        ]
        result.filter_used = {
            "intent": intent if use_intent else None,
            "scheme": scheme if use_scheme else None,
        }
        result.ladder_step = step
        break

    top_score = max((chunk.score for chunk in result.chunks), default=0.0)
    result.below_threshold = not result.chunks or top_score < settings.similarity_threshold
    return result


# --------------------------------------------------------------------------- #
# CLI probe
# --------------------------------------------------------------------------- #


def format_result(result: RetrievalResult, *, k: int) -> str:
    active_filters = {
        key: value
        for key, value in result.filter_used.items()
        if value is not None
    }
    filter_text = (
        ", ".join(f"{key}={value}" for key, value in active_filters.items())
        if active_filters
        else "none"
    )
    lines = [
        f"intent:        {result.intent or '-'}",
        f"scheme:        {result.scheme or '-'}",
        f"ladder step:   {result.ladder_step}",
        f"filter used:   {filter_text}",
        f"fallback url:  {result.fallback_url or '-'}",
        f"below thresh:  {str(result.below_threshold).lower()}",
        "",
    ]
    if not result.chunks:
        lines.append("no relevant chunks (corpus cannot answer this question)")
        return "\n".join(lines)

    lines.append(
        f"{'score':>6}  {'chunk_id':46}  {'scheme':34}  {'section':22}  source"
    )
    lines.append("-" * 150)
    for chunk in result.chunks[:k]:
        lines.append(
            f"{chunk.score:6.3f}  {chunk.chunk_id:46}  "
            f"{chunk.scheme[:34]:34}  {chunk.section[:22]:22}  {chunk.source_url}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.stages.retriever", description=__doc__
    )
    parser.add_argument("--query", required=True, help="question to retrieve facts for")
    parser.add_argument("--k", type=int, default=5, help="chunks to return (default: 5)")
    args = parser.parse_args(argv)

    try:
        result = retrieve(args.query, k=args.k)
    except RetrievalError as exc:
        print(f"retrieval failed: {exc}", file=sys.stderr)
        return 1

    print(f"query: {args.query}")
    print(format_result(result, k=args.k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
