"""STAGE 3 — Embedding.

Embeds Stage 2 chunks with `all-MiniLM-L6-v2` (384-dim, L2-normalized) and keeps
a content-hash vector cache so unchanged chunks are never re-embedded.

Runtime is CPU: the corpus is 59 chunks and one query is a single short string.
The model revision is pinned (see `config.settings`) for reproducible re-ingests.

Input:  storage/chunks/chunks.jsonl
Output: vectors (in memory) + storage/embeddings.cache.json + storage/embedding.log

CLI probe (raw Chroma, no retriever logic yet):
    python -m src.stages.embedder --probe "expense ratio hdfc flexi cap"
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import EMBEDDING_DIM, get_settings
from src.models.schemas import Chunk

CACHE_FILENAME = "embeddings.cache.json"
LOG_FILENAME = "embedding.log"


class EmbeddingError(RuntimeError):
    """The embedding model or vector cache violated a contract."""


@dataclass(slots=True)
class EmbedStats:
    total: int
    hits: int
    embedded: int

    def format(self) -> str:
        return (
            f"embeddings: {self.total} chunks · "
            f"cache hits {self.hits} · newly embedded {self.embedded}"
        )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


class Embedder:
    """Thin wrapper that enforces the Stage 3 contract (dim + normalization)."""

    def __init__(
        self,
        model_name: str | None = None,
        revision: str | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.revision = revision or settings.embedding_revision

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised only without deps
            raise EmbeddingError(
                "sentence-transformers is not installed; run ./groww install"
            ) from exc

        self._model = SentenceTransformer(
            self.model_name,
            revision=self.revision,
            device=device,
        )
        getter = getattr(self._model, "get_embedding_dimension", None)
        dim = getter() if getter else self._model.get_sentence_embedding_dimension()
        if dim != EMBEDDING_DIM:
            raise EmbeddingError(
                f"{self.model_name} returns {dim}-dim vectors, expected {EMBEDDING_DIM}"
            )

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(texts), EMBEDDING_DIM):
            raise EmbeddingError(
                f"expected {(len(texts), EMBEDDING_DIM)} vectors, got {vectors.shape}"
            )

        # Defensive re-normalization: cosine space assumes unit vectors.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


# --------------------------------------------------------------------------- #
# Content-hash cache
# --------------------------------------------------------------------------- #


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class EmbeddingCache:
    """`content_hash -> vector`. Invalidated when model or revision changes."""

    def __init__(self, path: Path, *, model: str, revision: str) -> None:
        self.path = path
        self.model = model
        self.revision = revision
        self._vectors: dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if (
            payload.get("model") != self.model
            or payload.get("revision") != self.revision
            or payload.get("dim") != EMBEDDING_DIM
        ):
            return

        for key, values in (payload.get("vectors") or {}).items():
            vector = np.asarray(values, dtype=np.float32)
            if vector.shape == (EMBEDDING_DIM,):
                self._vectors[key] = vector

    def get(self, content_hash: str) -> np.ndarray | None:
        return self._vectors.get(content_hash)

    def put(self, content_hash: str, vector: np.ndarray) -> None:
        if vector.shape != (EMBEDDING_DIM,):
            raise EmbeddingError(f"cannot cache a {vector.shape} vector")
        self._vectors[content_hash] = np.asarray(vector, dtype=np.float32)

    def __len__(self) -> int:
        return len(self._vectors)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "revision": self.revision,
            "dim": EMBEDDING_DIM,
            "vectors": {key: vector.tolist() for key, vector in self._vectors.items()},
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self.path)


def embed_chunks(
    chunks: list[Chunk],
    embedder: Any,
    cache: EmbeddingCache,
    *,
    batch_size: int = 32,
) -> tuple[np.ndarray, EmbedStats]:
    """Embed only cache misses; return an L2-normalized matrix in chunk order."""
    matrix = np.zeros((len(chunks), EMBEDDING_DIM), dtype=np.float32)
    missing_texts: list[str] = []
    missing_indexes: list[int] = []

    for index, chunk in enumerate(chunks):
        cached = cache.get(chunk.content_hash)
        if cached is None:
            missing_texts.append(chunk.text)
            missing_indexes.append(index)
        else:
            matrix[index] = cached

    if missing_texts:
        fresh = embedder.encode(missing_texts, batch_size=batch_size)
        if fresh.shape != (len(missing_texts), EMBEDDING_DIM):
            raise EmbeddingError(
                f"embedder returned {fresh.shape}, expected "
                f"{(len(missing_texts), EMBEDDING_DIM)}"
            )
        for index, vector in zip(missing_indexes, fresh, strict=True):
            matrix[index] = vector
            cache.put(chunks[index].content_hash, vector)

    return matrix, EmbedStats(
        total=len(chunks),
        hits=len(chunks) - len(missing_texts),
        embedded=len(missing_texts),
    )


def append_cache_log(path: Path, stats: EmbedStats, *, model: str, revision: str) -> None:
    """Append one JSON line per run — the audit trail the exit gate asks for."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "at": _now(),
        "model": model,
        "revision": revision,
        "total": stats.total,
        "hits": stats.hits,
        "embedded": stats.embedded,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def embed_and_upsert(*, dry_run: bool = False) -> int:
    """Embed chunks, upsert a fresh versioned collection, promote on success."""
    from src.stages.chunker import read_chunks
    from src.store import chroma

    settings = get_settings()
    chunks_path = settings.data_dir / "chunks" / "chunks.jsonl"
    if not chunks_path.exists():
        print(f"no chunks at {chunks_path}; run the chunk stage first", file=sys.stderr)
        return 1

    chunks = read_chunks(chunks_path)
    if not chunks:
        print(f"no chunks in {chunks_path}", file=sys.stderr)
        return 1

    embedder = Embedder()
    cache = EmbeddingCache(
        settings.data_dir / CACHE_FILENAME,
        model=embedder.model_name,
        revision=embedder.revision,
    )
    vectors, stats = embed_chunks(
        chunks, embedder, cache, batch_size=settings.embedding_batch_size
    )
    print(stats.format())

    if dry_run:
        print("dry run — nothing written")
        return 0

    cache.save()
    append_cache_log(
        settings.data_dir / LOG_FILENAME,
        stats,
        model=embedder.model_name,
        revision=embedder.revision,
    )

    current = chroma.current_collection_name(settings)
    target = chroma.next_collection_name(current)
    previous_count = chroma.existing_count(current)

    print(f"collection: {current} → {target}")
    collection = chroma.get_collection(target, fresh=True)
    chroma.upsert_chunks(collection, chunks, vectors)

    count = collection.count()
    if count != len(chunks):
        print(
            f"aborting promotion: collection has {count} vectors, expected {len(chunks)}",
            file=sys.stderr,
        )
        return 1

    if previous_count and abs(count - previous_count) / previous_count > 0.5:
        print(
            f"aborting promotion: count moved {previous_count} → {count} (>50% deviation)",
            file=sys.stderr,
        )
        return 1

    chroma.promote_collection(settings, target)
    print(f"promoted {target} ({count} vectors); pointer updated")
    return 0


# --------------------------------------------------------------------------- #
# CLI probe — raw Chroma, deliberately no retriever logic
# --------------------------------------------------------------------------- #


def probe(query: str, *, k: int = 5, collection_name: str | None = None) -> int:
    from src.store import chroma

    settings = get_settings()
    name = collection_name or chroma.current_collection_name(settings)
    if chroma.existing_count(name) is None:
        print(f"collection not found: {name}; run ./groww ingest first", file=sys.stderr)
        return 1

    collection = chroma.get_collection(name)
    embedder = Embedder()
    vector = embedder.encode_one(query)

    result = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=max(1, k),
        include=["metadatas", "distances", "documents"],
    )

    ids = (result.get("ids") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]

    print(f"collection: {name} ({collection.count()} vectors)")
    print(f"query: {query}")
    print("")
    print(f"{'score':>6}  {'chunk_id':46}  {'scheme':34}  section")
    print("-" * 120)
    for chunk_id, distance, meta in zip(ids, distances, metadatas, strict=False):
        score = max(0.0, 1.0 - float(distance))
        meta = meta or {}
        print(
            f"{score:6.3f}  {chunk_id:46}  "
            f"{str(meta.get('scheme', ''))[:34]:34}  {meta.get('section', '')}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.stages.embedder", description=__doc__)
    parser.add_argument("--probe", metavar="QUERY", help="top-k nearest chunks for a query")
    parser.add_argument("--k", type=int, default=5, help="neighbours to print (default: 5)")
    parser.add_argument("--collection", default=None, help="collection name override")
    parser.add_argument("--dry-run", action="store_true", help="embed and validate only")
    args = parser.parse_args(argv)

    if args.probe:
        return probe(args.probe, k=args.k, collection_name=args.collection)
    return embed_and_upsert(dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
