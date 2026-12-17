"""Environment-backed configuration for RAG Builder SDK and Option A HTTP service."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def normalize_async_postgres_url(raw_url: str) -> str:
    """Normalize PostgreSQL URLs to SQLAlchemy asyncpg format and translate sslmode."""
    url = raw_url.strip()
    if url.startswith("postgresql+psycopg://"):
        url = url.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)

    parsed = urlsplit(url)
    if not parsed.query:
        return url

    params = []
    seen_ssl = False
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        lower_key = key.lower()
        if lower_key == "sslmode":
            if not seen_ssl:
                if value.lower() in {"disable", "allow"}:
                    params.append(("ssl", "disable"))
                else:
                    params.append(("ssl", "require"))
                seen_ssl = True
            continue
        if lower_key == "ssl":
            seen_ssl = True
        params.append((key, value))

    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(params), parsed.fragment)
    )


class Config(BaseSettings):
    """Configuration shared across the RAGBuilder SDK and Option A HTTP service."""

    model_config = SettingsConfigDict(
        env_file=ROOT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Service & Runtime
    environment: Literal["development", "testing", "production"] = Field(
        default="development",
        validation_alias=AliasChoices("ENVIRONMENT", "RAG_BUILDER_ENVIRONMENT"),
    )
    log_level: str = Field(
        default="INFO",
        validation_alias=AliasChoices("LOG_LEVEL", "RAG_BUILDER_LOG_LEVEL"),
    )
    host: str = Field(
        default="0.0.0.0",
        validation_alias=AliasChoices("HOST", "RAG_BUILDER_HOST"),
    )
    port: int = Field(
        default=8002,
        ge=1,
        le=65535,
        validation_alias=AliasChoices("PORT", "RAG_BUILDER_PORT"),
    )

    # PostgreSQL pgvector (CONTRACTS.md Section 6: app_user with FORCE ROW LEVEL SECURITY)
    use_rds: bool = Field(
        default=True,
        validation_alias=AliasChoices("USE_RDS", "RAG_BUILDER_USE_RDS", "useRds"),
    )
    database_url: str = Field(
        default="postgresql+asyncpg://app_user:app_pass@localhost:5432/support_ai_db",
        validation_alias=AliasChoices("DATABASE_URL", "RAG_BUILDER_DATABASE_URL"),
    )
    local_database_url: str = Field(
        default="postgresql+asyncpg://app_user:app_pass@localhost:5433/support_ai_db",
        validation_alias=AliasChoices("LOCAL_DATABASE_URL", "RAG_BUILDER_LOCAL_DATABASE_URL"),
    )
    db_pool_size: int = Field(
        default=5,
        ge=1,
        le=20,
        validation_alias=AliasChoices("DB_POOL_SIZE", "RAG_BUILDER_DB_POOL_SIZE"),
    )
    db_max_overflow: int = Field(
        default=5,
        ge=0,
        le=20,
        validation_alias=AliasChoices("DB_MAX_OVERFLOW", "RAG_BUILDER_DB_MAX_OVERFLOW"),
    )

    # Optional Redis (job status & HMAC replay protection)
    redis_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("REDIS_URL", "RAG_BUILDER_REDIS_URL"),
    )

    # Service-to-Service Auth (CONTRACTS.md v4.1)
    internal_service_key: str = Field(
        default="dev-internal-service-key-change-in-production",
        validation_alias=AliasChoices("INTERNAL_SERVICE_KEY", "RAG_BUILDER_INTERNAL_SERVICE_KEY"),
    )
    internal_signature_max_skew_seconds: int = Field(
        default=60,
        ge=1,
        le=300,
        validation_alias=AliasChoices(
            "INTERNAL_SIGNATURE_MAX_SKEW_SECONDS",
            "RAG_BUILDER_INTERNAL_SIGNATURE_MAX_SKEW_SECONDS",
        ),
    )
    allowed_internal_services: str = Field(
        default="agentic-backend,agent-orchestrator",
        validation_alias=AliasChoices(
            "ALLOWED_INTERNAL_SERVICES",
            "RAG_BUILDER_ALLOWED_INTERNAL_SERVICES",
        ),
    )
    rag_service_token: str | None = Field(
        default="dev-rag-service-token-change-in-production",
        validation_alias=AliasChoices("RAG_SERVICE_TOKEN", "RAG_BUILDER_SERVICE_TOKEN"),
    )

    # Free Local Embedding & Reranking (zero paid API calls)
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias=AliasChoices("RAG_BUILDER_EMBEDDING_MODEL", "EMBEDDING_MODEL"),
    )
    embedding_dim: int = Field(
        default=384,
        ge=1,
        validation_alias=AliasChoices("RAG_BUILDER_EMBEDDING_DIM", "EMBEDDING_DIM"),
    )
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=512,
        validation_alias=AliasChoices("RAG_BUILDER_EMBEDDING_BATCH_SIZE", "EMBEDDING_BATCH_SIZE"),
    )
    rerank_model: str | None = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        validation_alias=AliasChoices("RAG_BUILDER_RERANK_MODEL", "RERANK_MODEL"),
    )
    rerank_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("RAG_BUILDER_RERANK_ENABLED", "RERANK_ENABLED"),
    )
    rerank_candidate_multiplier: int = Field(
        default=4,
        ge=1,
        le=20,
        validation_alias=AliasChoices(
            "RAG_BUILDER_RERANK_CANDIDATE_MULTIPLIER",
            "RERANK_CANDIDATE_MULTIPLIER",
        ),
    )
    preload_models: bool = Field(
        default=False,
        validation_alias=AliasChoices("RAG_BUILDER_PRELOAD_MODELS", "PRELOAD_MODELS"),
    )

    # Chunking, Retrieval & Upload Bounds
    chunk_max_tokens: int = Field(
        default=220,
        ge=32,
        le=2048,
        validation_alias=AliasChoices("RAG_BUILDER_CHUNK_MAX_TOKENS", "CHUNK_MAX_TOKENS"),
    )
    chunk_overlap_tokens: int = Field(
        default=30,
        ge=0,
        le=512,
        validation_alias=AliasChoices("RAG_BUILDER_CHUNK_OVERLAP_TOKENS", "CHUNK_OVERLAP_TOKENS"),
    )
    default_sibling_window: int = Field(
        default=0,
        ge=0,
        le=3,
        validation_alias=AliasChoices("RAG_BUILDER_SIBLING_WINDOW", "SIBLING_WINDOW"),
    )
    max_upload_bytes: int = Field(
        default=25 * 1024 * 1024,
        ge=1024,
        validation_alias=AliasChoices("RAG_MAX_UPLOAD_BYTES", "RAG_BUILDER_MAX_UPLOAD_BYTES"),
    )
    max_chunks_per_db_batch: int = Field(
        default=100,
        ge=1,
        le=100,
        validation_alias=AliasChoices("RAG_BUILDER_MAX_CHUNKS_PER_DB_BATCH"),
    )
    job_ttl_seconds: int = Field(
        default=3600,
        ge=60,
        validation_alias=AliasChoices("RAG_BUILDER_JOB_TTL_SECONDS", "JOB_TTL_SECONDS"),
    )
    cache_dir: Path = Field(
        default=Path("./cache"),
        validation_alias=AliasChoices("RAG_BUILDER_CACHE_DIR", "CACHE_DIR"),
    )

    @field_validator("database_url", "local_database_url")
    @classmethod
    def validate_db_urls(cls, value: str) -> str:
        return normalize_async_postgres_url(value)

    @field_validator("redis_url", "rag_service_token", "rerank_model")
    @classmethod
    def strip_optional_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def validate_runtime(self) -> Config:
        if not self.use_rds:
            self.database_url = self.local_database_url

        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly less than chunk_max_tokens")

        if self.environment == "production":
            key = (self.internal_service_key or "").strip()
            if not key or len(key) < 32 or key.startswith("dev-"):
                raise ValueError(
                    "INTERNAL_SERVICE_KEY must be a non-default secret of at least "
                    "32 characters in production"
                )
            token = (self.rag_service_token or "").strip()
            if not token or len(token) < 16 or token.startswith("dev-"):
                raise ValueError(
                    "RAG_SERVICE_TOKEN must be a non-default secret of at least "
                    "16 characters in production"
                )
        return self

    @property
    def allowed_services_set(self) -> frozenset[str]:
        return frozenset(
            item.strip() for item in self.allowed_internal_services.split(",") if item.strip()
        )


@lru_cache
def get_settings() -> Config:
    """Return cached singleton Config instance."""
    return Config()
