"""Runtime configuration. All values are env-overridable (see .env.example)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Placeholder until Phase 0 exit gate verifies a live Groq model id.
MODEL_UNVERIFIED = "TBD"

# Stage 3 contract (architecture §6). The revision is the Hugging Face commit SHA
# resolved 2026-06-01; pinning makes re-ingests reproducible.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIM = 384


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: SecretStr | None = None
    groq_model: str = MODEL_UNVERIFIED
    groq_timeout_seconds: float = 30.0
    llm_max_tokens: int = 220

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str = DEFAULT_EMBEDDING_REVISION
    embedding_batch_size: int = 32

    data_dir: Path = Path("./storage")
    chroma_dir: Path = Path("./storage/chroma")
    chroma_collection: str = "mf_faq_v1"

    top_k: int = 5
    similarity_threshold: float = 0.35
    max_input_chars: int = 500
    max_answer_sentences: int = 3
    rate_limit_per_minute: int = 60
    rate_limit_window_seconds: int = 60

    @property
    def groq_model_verified(self) -> bool:
        return self.groq_model not in ("", MODEL_UNVERIFIED)


@lru_cache
def get_settings() -> Settings:
    return Settings()
