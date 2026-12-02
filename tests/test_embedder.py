"""Stage 3 (Embedding) gates. Offline: a fake embedder exercises the cache."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from config.corpus import allowed_urls
from config.settings import EMBEDDING_DIM
from src.models.schemas import Chunk
from src.stages import embedder
from src.stages.embedder import EmbeddingCache, EmbeddingError, embed_chunks

FETCHED = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
SOURCE_URL = next(iter(allowed_urls()))


def make_chunk(index: int, *, text: str | None = None, content_hash: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"hdfc-flexi-cap#{index:04d}",
        scheme="HDFC Flexi Cap Fund Direct Growth",
        section="Expense Ratio",
        intent_tags=["expense_ratio"],
        text=text or f"Scheme: X\nSection: Expense Ratio\nText: expense ratio fact {index}",
        source_url=SOURCE_URL,
        page_title="HDFC Flexi Cap Fund Direct Growth",
        fetched_at=FETCHED,
        content_hash=content_hash or f"hash-{index}",
    )


class FakeEmbedder:
    """Deterministic one-hot vectors; records what was actually embedded."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for index, text in enumerate(texts):
            vectors[index, (sum(map(ord, text)) + index) % self.dim] = 1.0
        return vectors


def make_cache(path: Path, *, revision: str = "rev1") -> EmbeddingCache:
    return EmbeddingCache(path, model="fake-model", revision=revision)


# --------------------------------------------------------------------------- #
# Cache behaviour
# --------------------------------------------------------------------------- #


def test_first_run_embeds_every_chunk(tmp_path: Path) -> None:
    chunks = [make_chunk(i) for i in range(3)]
    model = FakeEmbedder()
    cache = make_cache(tmp_path / "cache.json")

    vectors, stats = embed_chunks(chunks, model, cache)

    assert vectors.shape == (3, EMBEDDING_DIM)
    assert stats.embedded == 3
    assert stats.hits == 0
    assert len(model.calls) == 1
    assert len(model.calls[0]) == 3

    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_second_run_reuses_cache_and_skips_the_model(tmp_path: Path) -> None:
    chunks = [make_chunk(i) for i in range(3)]
    cache_path = tmp_path / "cache.json"

    first_cache = make_cache(cache_path)
    embed_chunks(chunks, FakeEmbedder(), first_cache)
    first_cache.save()

    second_model = FakeEmbedder()
    vectors, stats = embed_chunks(chunks, second_model, make_cache(cache_path))

    assert stats.hits == 3
    assert stats.embedded == 0
    assert second_model.calls == []
    assert vectors.shape == (3, EMBEDDING_DIM)


def test_only_changed_chunks_are_re_embedded(tmp_path: Path) -> None:
    chunks = [make_chunk(i) for i in range(3)]
    cache_path = tmp_path / "cache.json"
    first_cache = make_cache(cache_path)
    embed_chunks(chunks, FakeEmbedder(), first_cache)
    first_cache.save()

    changed = chunks[:2] + [make_chunk(2, text="a revised fact", content_hash="hash-new")]
    model = FakeEmbedder()
    _, stats = embed_chunks(changed, model, make_cache(cache_path))

    assert stats.embedded == 1
    assert stats.hits == 2
    assert model.calls == [["a revised fact"]]


def test_cache_is_invalidated_when_revision_changes(tmp_path: Path) -> None:
    chunks = [make_chunk(0)]
    cache_path = tmp_path / "cache.json"
    first_cache = make_cache(cache_path)
    embed_chunks(chunks, FakeEmbedder(), first_cache)
    first_cache.save()

    model = FakeEmbedder()
    _, stats = embed_chunks(chunks, model, make_cache(cache_path, revision="rev2"))

    assert stats.embedded == 1
    assert len(model.calls) == 1


def test_cache_is_invalidated_when_model_changes(tmp_path: Path) -> None:
    chunks = [make_chunk(0)]
    cache_path = tmp_path / "cache.json"
    first_cache = make_cache(cache_path)
    embed_chunks(chunks, FakeEmbedder(), first_cache)
    first_cache.save()

    other = EmbeddingCache(cache_path, model="other-model", revision="rev1")
    assert len(other) == 0


def test_corrupt_cache_is_ignored(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    cache_path.write_text("{not json", encoding="utf-8")

    cache = make_cache(cache_path)
    assert len(cache) == 0


def test_cache_payload_records_contract(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    chunks = [make_chunk(0)]
    cache = make_cache(cache_path)
    embed_chunks(chunks, FakeEmbedder(), cache)
    cache.save()

    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["dim"] == EMBEDDING_DIM
    assert payload["model"] == "fake-model"
    assert payload["revision"] == "rev1"
    assert "hash-0" in payload["vectors"]


# --------------------------------------------------------------------------- #
# Failure modes
# --------------------------------------------------------------------------- #


def test_wrong_dimension_is_rejected(tmp_path: Path) -> None:
    class WrongDim(FakeEmbedder):
        def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
            return np.zeros((len(texts), 8), dtype=np.float32)

    with pytest.raises(EmbeddingError):
        embed_chunks([make_chunk(0)], WrongDim(), make_cache(tmp_path / "cache.json"))


def test_cache_rejects_wrong_dimension_vector(tmp_path: Path) -> None:
    cache = make_cache(tmp_path / "cache.json")
    with pytest.raises(EmbeddingError):
        cache.put("hash", np.zeros(7, dtype=np.float32))


# --------------------------------------------------------------------------- #
# Audit log
# --------------------------------------------------------------------------- #


def test_cache_log_appends_one_line_per_run(tmp_path: Path) -> None:
    log_path = tmp_path / "embedding.log"
    stats = embedder.EmbedStats(total=59, hits=59, embedded=0)

    embedder.append_cache_log(log_path, stats, model="fake-model", revision="rev1")
    embedder.append_cache_log(log_path, stats, model="fake-model", revision="rev1")

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    entry: dict[str, Any] = json.loads(lines[-1])
    assert entry["total"] == 59
    assert entry["hits"] == 59
    assert entry["embedded"] == 0
    assert entry["at"].endswith("Z")


def test_stats_format_mentions_hits_and_embedded() -> None:
    text = embedder.EmbedStats(total=10, hits=8, embedded=2).format()
    assert "10 chunks" in text
    assert "cache hits 8" in text
    assert "newly embedded 2" in text


# --------------------------------------------------------------------------- #
# Orchestration (fake model, real Chroma in a temp dir)
# --------------------------------------------------------------------------- #


def test_embed_and_upsert_promotes_then_reuses_cache(tmp_path: Path, monkeypatch: Any) -> None:
    pytest.importorskip("chromadb")

    from config.settings import Settings
    from src.stages import chunker
    from src.store import chroma

    settings = Settings(data_dir=tmp_path, chroma_dir=tmp_path / "chroma")
    monkeypatch.setattr(embedder, "get_settings", lambda: settings)
    monkeypatch.setattr(chroma, "get_settings", lambda: settings)

    class LocalEmbedder(FakeEmbedder):
        model_name = "fake-model"
        revision = "rev-test"

    monkeypatch.setattr(embedder, "Embedder", LocalEmbedder)

    chunks = [make_chunk(i) for i in range(3)]
    chunker.write_chunks(chunks, tmp_path / "chunks" / "chunks.jsonl")

    assert embedder.embed_and_upsert() == 0
    pointer = tmp_path / chroma.POINTER_FILENAME
    assert pointer.read_text().strip() == "mf_faq_v2"
    assert chroma.existing_count("mf_faq_v2") == 3

    assert embedder.embed_and_upsert() == 0
    assert pointer.read_text().strip() == "mf_faq_v3"
    assert chroma.existing_count("mf_faq_v3") == 3

    log_entries = [
        json.loads(line)
        for line in (tmp_path / embedder.LOG_FILENAME).read_text().splitlines()
    ]
    assert [entry["embedded"] for entry in log_entries] == [3, 0]
    assert [entry["hits"] for entry in log_entries] == [0, 3]
