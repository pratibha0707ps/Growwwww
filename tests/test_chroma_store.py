"""Stage 3 store gates: cosine space, upsert, versioning, atomic promotion."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("chromadb")

from config.settings import EMBEDDING_DIM, Settings  # noqa: E402
from src.models.schemas import Chunk  # noqa: E402
from src.store import chroma  # noqa: E402

FETCHED = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
SOURCE_URL = "https://groww.in/mutual-funds/hdfc-mutual-funds"


def make_chunk(index: int, *, section: str = "Expense Ratio") -> Chunk:
    return Chunk(
        chunk_id=f"chunk-{index}",
        scheme="HDFC Flexi Cap Fund Direct Growth",
        section=section,
        intent_tags=["expense_ratio"],
        text=f"Scheme: X\nSection: {section}\nText: fact {index}",
        source_url=SOURCE_URL,
        page_title="HDFC Flexi Cap Fund Direct Growth",
        fetched_at=FETCHED,
        content_hash=f"hash-{index}",
    )


def one_hot(index: int) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vector[index] = 1.0
    return vector


def make_store(tmp_path: Path) -> tuple[object, Settings]:
    settings = Settings(data_dir=tmp_path, chroma_dir=tmp_path / "chroma")
    client = chroma.get_client(settings.chroma_dir)
    return client, settings


# --------------------------------------------------------------------------- #
# Collection contract
# --------------------------------------------------------------------------- #


def test_collection_uses_cosine_space(tmp_path: Path) -> None:
    client, _ = make_store(tmp_path)
    collection = chroma.get_collection("mf_faq_v1", fresh=True, client=client)

    assert collection.metadata is not None
    assert collection.metadata.get("hnsw:space") == "cosine"


def test_upsert_writes_ids_documents_and_metadata(tmp_path: Path) -> None:
    client, _ = make_store(tmp_path)
    collection = chroma.get_collection("mf_faq_v1", fresh=True, client=client)
    chunks = [make_chunk(0), make_chunk(1)]

    written = chroma.upsert_chunks(collection, chunks, np.stack([one_hot(0), one_hot(1)]))

    assert written == 2
    assert collection.count() == 2
    stored = collection.get(ids=["chunk-0"])
    meta = stored["metadatas"][0]
    assert meta["scheme"] == "HDFC Flexi Cap Fund Direct Growth"
    assert meta["intent_tags"] == "expense_ratio"
    assert meta["source_url"] == SOURCE_URL
    assert meta["content_hash"] == "hash-0"
    assert "Text:" in stored["documents"][0]


def test_upsert_is_idempotent_on_chunk_id(tmp_path: Path) -> None:
    client, _ = make_store(tmp_path)
    collection = chroma.get_collection("mf_faq_v1", fresh=True, client=client)
    chunk = make_chunk(0)

    chroma.upsert_chunks(collection, [chunk], np.stack([one_hot(0)]))
    chroma.upsert_chunks(collection, [chunk], np.stack([one_hot(1)]))

    assert collection.count() == 1


def test_nearest_neighbour_query_returns_the_matching_chunk(tmp_path: Path) -> None:
    client, _ = make_store(tmp_path)
    collection = chroma.get_collection("mf_faq_v1", fresh=True, client=client)
    chunks = [make_chunk(0), make_chunk(1)]
    chroma.upsert_chunks(collection, chunks, np.stack([one_hot(0), one_hot(1)]))

    result = collection.query(query_embeddings=[one_hot(1).tolist()], n_results=1)

    assert result["ids"][0] == ["chunk-1"]
    assert result["distances"][0][0] == pytest.approx(0.0, abs=1e-5)


def test_mismatched_vectors_are_rejected(tmp_path: Path) -> None:
    client, _ = make_store(tmp_path)
    collection = chroma.get_collection("mf_faq_v1", fresh=True, client=client)

    with pytest.raises(chroma.StoreError):
        chroma.upsert_chunks(collection, [make_chunk(0)], np.zeros((2, EMBEDDING_DIM)))
    with pytest.raises(chroma.StoreError):
        chroma.upsert_chunks(collection, [make_chunk(0)], np.zeros((1, 7)))


# --------------------------------------------------------------------------- #
# Versioning + promotion
# --------------------------------------------------------------------------- #


def test_existing_count_distinguishes_missing_from_empty(tmp_path: Path) -> None:
    client, _ = make_store(tmp_path)

    assert chroma.existing_count("mf_faq_v9", client=client) is None

    chroma.get_collection("mf_faq_v9", fresh=True, client=client)
    assert chroma.existing_count("mf_faq_v9", client=client) == 0


def test_next_collection_increments_version() -> None:
    assert chroma.next_collection_name("mf_faq_v1") == "mf_faq_v2"
    assert chroma.next_collection_name("mf_faq_v12") == "mf_faq_v13"
    assert chroma.next_collection_name("custom") == "mf_faq_v1"


def test_current_collection_prefers_pointer(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, chroma_collection="mf_faq_v1")

    assert chroma.current_collection_name(settings) == "mf_faq_v1"

    chroma.promote_collection(settings, "mf_faq_v4")
    assert (tmp_path / chroma.POINTER_FILENAME).read_text().strip() == "mf_faq_v4"
    assert chroma.current_collection_name(settings) == "mf_faq_v4"


def test_promotion_rejects_garbage_pointer(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, chroma_collection="mf_faq_v1")
    (tmp_path / chroma.POINTER_FILENAME).write_text("not-a-collection\n", encoding="utf-8")

    assert chroma.current_collection_name(settings) == "mf_faq_v1"
