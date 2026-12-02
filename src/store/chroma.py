"""ChromaDB persistence for Stage 3 and Stage 4.

The collection is versioned (`mf_faq_v{n}`) and promoted atomically: a run writes
a fresh collection, validates its size, and only then rewrites
`storage/current_collection`. A failed build therefore never breaks retrieval.

`hnsw:space = cosine` is set at creation; Stage 3 vectors are L2-normalized, so
Chroma's cosine distance is `1 - similarity`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import EMBEDDING_DIM, Settings, get_settings
from src.models.schemas import Chunk

COLLECTION_PREFIX = "mf_faq_v"
POINTER_FILENAME = "current_collection"
UPSERT_BATCH_SIZE = 100

_VERSION_RE = re.compile(rf"^{COLLECTION_PREFIX}(\d+)$")


class StoreError(RuntimeError):
    """ChromaDB rejected an operation or a contract was violated."""


# --------------------------------------------------------------------------- #
# Client / collections
# --------------------------------------------------------------------------- #


def get_client(path: Path | None = None) -> Any:
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
    except ImportError as exc:  # pragma: no cover - exercised only without deps
        raise StoreError("chromadb is not installed; run ./groww install") from exc

    settings = get_settings()
    return chromadb.PersistentClient(
        path=str(path or settings.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection(name: str, *, fresh: bool = False, client: Any | None = None) -> Any:
    """Get/create the collection. `fresh=True` drops any existing one first."""
    client = client or get_client()
    if fresh:
        try:
            client.delete_collection(name)
        except Exception:  # noqa: BLE001 - absent collection is the desired state
            pass
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def existing_count(name: str, *, client: Any | None = None) -> int | None:
    """Count without creating the collection; None if it does not exist."""
    client = client or get_client()
    try:
        return client.get_collection(name).count()
    except Exception:  # noqa: BLE001 - absent/invalid => not present
        return None


# --------------------------------------------------------------------------- #
# Versioning + promotion
# --------------------------------------------------------------------------- #


def parse_version(name: str) -> int | None:
    match = _VERSION_RE.match(name)
    return int(match.group(1)) if match else None


def next_collection_name(current: str) -> str:
    return f"{COLLECTION_PREFIX}{(parse_version(current) or 0) + 1}"


def current_collection_name(settings: Settings | None = None) -> str:
    """Pointer file wins; fall back to the configured base collection."""
    settings = settings or get_settings()
    pointer = settings.data_dir / POINTER_FILENAME
    if pointer.exists():
        name = pointer.read_text(encoding="utf-8").strip()
        if parse_version(name) is not None:
            return name
    return settings.chroma_collection


def promote_collection(settings: Settings, name: str) -> None:
    """Atomically point the app at `name`; only called after validation passes."""
    pointer = settings.data_dir / POINTER_FILENAME
    pointer.parent.mkdir(parents=True, exist_ok=True)
    tmp = pointer.with_suffix(".tmp")
    tmp.write_text(name + "\n", encoding="utf-8")
    tmp.replace(pointer)


# --------------------------------------------------------------------------- #
# Writes / reads
# --------------------------------------------------------------------------- #


def chunk_metadata(chunk: Chunk) -> dict[str, str]:
    """Chroma metadata only accepts scalars; intent tags are joined with `,`."""
    return {
        "chunk_id": chunk.chunk_id,
        "scheme": chunk.scheme,
        "section": chunk.section,
        "intent_tags": ",".join(chunk.intent_tags),
        "source_url": chunk.source_url,
        "page_title": chunk.page_title,
        "fetched_at": chunk.fetched_at.isoformat(),
        "content_hash": chunk.content_hash,
    }


def upsert_chunks(
    collection: Any,
    chunks: list[Chunk],
    vectors: np.ndarray,
    *,
    batch_size: int = UPSERT_BATCH_SIZE,
) -> int:
    if len(chunks) != len(vectors):
        raise StoreError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIM:
        raise StoreError(f"expected (*, {EMBEDDING_DIM}) vectors, got {vectors.shape}")

    for start in range(0, len(chunks), batch_size):
        window = slice(start, start + batch_size)
        batch = chunks[window]
        collection.upsert(
            ids=[chunk.chunk_id for chunk in batch],
            embeddings=vectors[window].tolist(),
            documents=[chunk.text for chunk in batch],
            metadatas=[chunk_metadata(chunk) for chunk in batch],
        )
    return len(chunks)
