"""Data models and Option A API schemas for RAG Builder."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

AccessLevel = Literal["public", "internal_staff", "admin_only"]
VALID_ACCESS_LEVELS: frozenset[str] = frozenset({"public", "internal_staff", "admin_only"})
EMBEDDING_DIM = 384


# ---------------------------------------------------------------------------
# SDK Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A searchable text chunk belonging to a tenant-scoped document."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    document_id: str = ""
    tenant_id: str | None = None
    chunk_index: int = 0
    title: str = ""
    access_level: AccessLevel = "public"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedBlock:
    """An ordered source block extracted before chunking."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text: str = ""
    block_type: str = "paragraph"
    heading_path: list[str] = field(default_factory=list)
    page_number: int | None = None
    sheet_name: str | None = None
    row_index: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """A parsed document made of ordered source blocks."""

    title: str = ""
    source_type: str = "text"
    blocks: list[ParsedBlock] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """Search result returned by the SDK and store layer."""

    content: str
    score: float | None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Option A HTTP Microservice Schemas (CONTRACTS.md v4.1)
# ---------------------------------------------------------------------------


class ErrorBody(BaseModel):
    """Canonical error detail payload (CONTRACTS.md §3.A)."""

    code: str
    message: str
    details: Any = None


class ErrorEnvelope(BaseModel):
    """Standardized error wrapper returned by all HTTP endpoints."""

    error: ErrorBody


class RetrieveRequest(BaseModel):
    """Request payload for POST /v1/kb/retrieve."""

    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=50)
    access_level: AccessLevel | None = None
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    sibling_window: int = Field(default=0, ge=0, le=3)
    use_rerank: bool | None = None

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        return cleaned


class RetrieveResultItem(BaseModel):
    """Canonical retrieval item aligned with Backend and Orchestrator."""

    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    title: str = Field(..., max_length=255)
    content: str
    access_level: AccessLevel
    similarity_score: float | None = None
    is_sibling: bool = False


class RetrieveResponse(BaseModel):
    """Response envelope for POST /v1/kb/retrieve."""

    results: list[RetrieveResultItem]


class RagIngestionJobResponse(BaseModel):
    """Status payload for POST /v1/ingestion/documents and GET /v1/ingestion/jobs/{job_id}."""

    job_id: uuid.UUID
    document_id: uuid.UUID | None = None
    org_id: uuid.UUID
    status: Literal["queued", "processing", "completed", "failed"]
    access_level: AccessLevel | None = None
    title: str | None = None
    chunks_created: int | None = None
    error_message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class RagDocumentStatusResponse(BaseModel):
    """Metadata and indexing summary for a Knowledge Base document."""

    document_id: uuid.UUID
    org_id: uuid.UUID
    title: str
    access_level: AccessLevel
    status: str
    chunk_count: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


class RagDocumentListResponse(BaseModel):
    """List wrapper returned by GET /v1/ingestion/documents."""

    documents: list[RagDocumentStatusResponse]


class RagDeleteDocumentResponse(BaseModel):
    """Result payload returned by DELETE /v1/ingestion/documents/{document_id}."""

    status: str
    document_id: uuid.UUID
    chunks_deleted: int = 0


class HealthResponse(BaseModel):
    """Liveness / readiness response."""

    status: str
