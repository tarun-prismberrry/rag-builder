"""PostgreSQL pgvector store enforcing app_user RLS and tier isolation (CONTRACTS.md §6)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DateTime,
    Integer,
    String,
    Text,
    and_,
    delete,
    event,
    func,
    or_,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from rag_builder.chunker import deterministic_chunk_id
from rag_builder.models import (
    EMBEDDING_DIM,
    VALID_ACCESS_LEVELS,
    AccessLevel,
    Chunk,
    RagDocumentStatusResponse,
    SearchResult,
)


class Base(DeclarativeBase):
    """Declarative base for pgvector table mappings."""


class KnowledgeBaseArticle(Base):
    """ORM mirror of Backend-owned `public.knowledge_base_articles` table."""

    __tablename__ = "knowledge_base_articles"

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    org_id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False, index=True)
    document_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    access_level: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


@event.listens_for(Session, "after_begin")
def _apply_tenant_context_on_begin(session: Session, _transaction, connection) -> None:
    """Re-apply transaction-local RLS org context whenever a session begins a transaction."""
    org_id = session.info.get("org_id")
    if org_id:
        connection.execute(
            text("SELECT set_config('app.current_org_id', :org_id, true)"),
            {"org_id": str(org_id)},
        )


def resolve_allowed_tiers(
    authorized_kb_tiers: Sequence[str],
    requested_tier: AccessLevel | None = None,
) -> list[AccessLevel]:
    """Validate optional tier filter against caller's authorized_kb_tiers."""
    normalized = [
        tier for tier in authorized_kb_tiers if tier in VALID_ACCESS_LEVELS
    ]
    if requested_tier is not None:
        if requested_tier not in normalized:
            raise PermissionError(
                f"Permission denied: caller lacks access to '{requested_tier}' KB tier"
            )
        return [requested_tier]
    return list(dict.fromkeys(normalized))  # type: ignore[return-value]


def _parse_uuid(value: uuid.UUID | str, *, field_name: str) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"Invalid UUID for {field_name}: {value!r}") from exc


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class PgVectorStore:
    """Multi-tenant pgvector repository connecting as non-superuser `app_user`."""

    def __init__(
        self,
        database_url: str,
        *,
        pool_size: int = 5,
        max_overflow: int = 5,
        embedding_dim: int = EMBEDDING_DIM,
        max_chunks_per_batch: int = 100,
        echo: bool = False,
        engine: AsyncEngine | None = None,
    ) -> None:
        self._owns_engine = engine is None
        self.engine: AsyncEngine = engine or create_async_engine(
            database_url,
            echo=echo,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_pre_ping=True,
        )
        self.session_factory = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        self.embedding_dim = embedding_dim
        self.max_chunks_per_batch = max_chunks_per_batch

    @asynccontextmanager
    async def tenant_session(self, org_id: uuid.UUID | str) -> AsyncIterator[AsyncSession]:
        """Open a transaction with transaction-local `SET LOCAL app.current_org_id`."""
        org_uuid = _parse_uuid(org_id, field_name="org_id")
        async with self.session_factory() as session:
            session.info["org_id"] = str(org_uuid)
            async with session.begin():
                await session.execute(
                    text("SELECT set_config('app.current_org_id', :org_id, true)"),
                    {"org_id": str(org_uuid)},
                )
                yield session

    async def health_check(self) -> bool:
        """Verify PostgreSQL connectivity."""
        async with self.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True

    async def replace_document_chunks(
        self,
        *,
        org_id: uuid.UUID | str,
        document_id: uuid.UUID | str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        replace: bool = True,
    ) -> int:
        """Atomically replace all chunks for (org_id, document_id) inside one RLS transaction."""
        if not chunks:
            raise ValueError("Cannot ingest 0 chunks")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length")

        org_uuid = _parse_uuid(org_id, field_name="org_id")
        doc_uuid = _parse_uuid(document_id, field_name="document_id")

        rows: list[KnowledgeBaseArticle] = []
        for idx, (chunk, vector) in enumerate(zip(chunks, embeddings, strict=True)):
            if len(vector) != self.embedding_dim:
                raise ValueError(
                    f"Embedding must have {self.embedding_dim} dimensions, got {len(vector)}"
                )
            if chunk.access_level not in VALID_ACCESS_LEVELS:
                raise ValueError(f"Unsupported access_level={chunk.access_level!r}")

            chunk_idx = chunk.chunk_index if chunk.chunk_index >= 0 else idx
            clean_title = (chunk.title or "KB Document").strip()[:255] or "KB Document"
            if len(clean_title) < 2:
                clean_title = "KB Document"
            clean_content = chunk.content.strip()
            if not clean_content:
                continue

            row_id = uuid.UUID(
                deterministic_chunk_id(org_uuid, doc_uuid, chunk_idx, clean_content)
            )
            rows.append(
                KnowledgeBaseArticle(
                    id=row_id,
                    org_id=org_uuid,
                    document_id=doc_uuid,
                    chunk_index=chunk_idx,
                    title=clean_title,
                    content=clean_content,
                    access_level=chunk.access_level,
                    embedding=vector,
                )
            )

        if not rows:
            raise ValueError("No non-empty chunks generated")

        async with self.tenant_session(org_uuid) as session:
            if replace:
                await session.execute(
                    delete(KnowledgeBaseArticle).where(
                        KnowledgeBaseArticle.org_id == org_uuid,
                        KnowledgeBaseArticle.document_id == doc_uuid,
                    )
                )

            for offset in range(0, len(rows), self.max_chunks_per_batch):
                session.add_all(rows[offset : offset + self.max_chunks_per_batch])
                await session.flush()

        return len(rows)

    async def delete_document(
        self,
        *,
        org_id: uuid.UUID | str,
        document_id: uuid.UUID | str,
    ) -> int:
        """Delete all chunks for (org_id, document_id) under RLS and return deleted count."""
        org_uuid = _parse_uuid(org_id, field_name="org_id")
        doc_uuid = _parse_uuid(document_id, field_name="document_id")

        async with self.tenant_session(org_uuid) as session:
            result = await session.execute(
                delete(KnowledgeBaseArticle).where(
                    KnowledgeBaseArticle.org_id == org_uuid,
                    KnowledgeBaseArticle.document_id == doc_uuid,
                )
            )
            return int(result.rowcount or 0)

    async def list_documents(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        access_level: AccessLevel | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[RagDocumentStatusResponse]:
        """List parent KB documents visible to caller's org and authorized_kb_tiers."""
        allowed_tiers = resolve_allowed_tiers(authorized_kb_tiers, access_level)
        if not allowed_tiers:
            return []

        org_uuid = _parse_uuid(org_id, field_name="org_id")
        stmt = (
            select(
                KnowledgeBaseArticle.document_id,
                KnowledgeBaseArticle.org_id,
                func.min(KnowledgeBaseArticle.title).label("title"),
                func.min(KnowledgeBaseArticle.access_level).label("access_level"),
                func.count(KnowledgeBaseArticle.id).label("chunk_count"),
                func.min(KnowledgeBaseArticle.created_at).label("created_at"),
                func.max(KnowledgeBaseArticle.created_at).label("updated_at"),
            )
            .where(
                KnowledgeBaseArticle.org_id == org_uuid,
                KnowledgeBaseArticle.access_level.in_(allowed_tiers),
            )
            .group_by(KnowledgeBaseArticle.document_id, KnowledgeBaseArticle.org_id)
            .order_by(func.max(KnowledgeBaseArticle.created_at).desc())
            .limit(limit)
            .offset(offset)
        )

        async with self.tenant_session(org_uuid) as session:
            rows = (await session.execute(stmt)).all()

        return [
            RagDocumentStatusResponse(
                document_id=r.document_id,
                org_id=r.org_id,
                title=r.title,
                access_level=r.access_level,
                status="completed",
                chunk_count=int(r.chunk_count),
                created_at=r.created_at,
                updated_at=r.updated_at,
            )
            for r in rows
        ]

    async def get_document(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        document_id: uuid.UUID | str,
    ) -> RagDocumentStatusResponse:
        """Fetch metadata for one KB document enforcing tenant barrier and tier access."""
        org_uuid = _parse_uuid(org_id, field_name="org_id")
        doc_uuid = _parse_uuid(document_id, field_name="document_id")

        stmt = (
            select(
                KnowledgeBaseArticle.document_id,
                KnowledgeBaseArticle.org_id,
                func.min(KnowledgeBaseArticle.title).label("title"),
                func.min(KnowledgeBaseArticle.access_level).label("access_level"),
                func.count(KnowledgeBaseArticle.id).label("chunk_count"),
                func.min(KnowledgeBaseArticle.created_at).label("created_at"),
                func.max(KnowledgeBaseArticle.created_at).label("updated_at"),
            )
            .where(
                KnowledgeBaseArticle.org_id == org_uuid,
                KnowledgeBaseArticle.document_id == doc_uuid,
            )
            .group_by(KnowledgeBaseArticle.document_id, KnowledgeBaseArticle.org_id)
        )

        async with self.tenant_session(org_uuid) as session:
            row = (await session.execute(stmt)).one_or_none()

        if row is None:
            raise LookupError("Knowledge base document not found in this organization")
        if row.access_level not in authorized_kb_tiers:
            raise PermissionError(
                f"Permission denied: caller lacks access to '{row.access_level}' KB tier"
            )

        return RagDocumentStatusResponse(
            document_id=row.document_id,
            org_id=row.org_id,
            title=row.title,
            access_level=row.access_level,
            status="completed",
            chunk_count=int(row.chunk_count),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def search(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        query_embedding: list[float],
        query_text: str | None = None,
        access_level: AccessLevel | None = None,
        limit: int = 5,
        candidate_limit: int | None = None,
        min_similarity: float | None = None,
        document_ids: Sequence[uuid.UUID | str] | None = None,
    ) -> list[SearchResult]:
        """Execute tenant- and tier-isolated exact cosine search in pgvector."""
        allowed_tiers = resolve_allowed_tiers(authorized_kb_tiers, access_level)
        if not allowed_tiers:
            return []
        if len(query_embedding) != self.embedding_dim:
            raise ValueError(
                f"Query embedding must have {self.embedding_dim} dimensions, "
                f"got {len(query_embedding)}"
            )

        org_uuid = _parse_uuid(org_id, field_name="org_id")
        fetch_limit = max(limit, candidate_limit or limit)

        filters: list[Any] = [
            KnowledgeBaseArticle.org_id == org_uuid,
            KnowledgeBaseArticle.access_level.in_(allowed_tiers),
            KnowledgeBaseArticle.embedding.is_not(None),
        ]
        if document_ids:
            doc_uuids = [_parse_uuid(doc_id, field_name="document_id") for doc_id in document_ids]
            filters.append(KnowledgeBaseArticle.document_id.in_(doc_uuids))

        distance_expr = KnowledgeBaseArticle.embedding.cosine_distance(query_embedding)
        similarity_expr = (1.0 - distance_expr).label("similarity_score")
        if min_similarity is not None:
            filters.append((1.0 - distance_expr) >= min_similarity)

        vector_stmt = (
            select(KnowledgeBaseArticle, similarity_expr)
            .where(*filters)
            .order_by(distance_expr.asc())
            .limit(fetch_limit)
        )

        # Also pull lexical matches into candidate pool when expanding candidates for reranking
        # (only if query_text has non-trivial terms) so exact error codes/terms surface too.
        lexical_stmt = None
        clean_query = (query_text or "").strip()
        if clean_query and fetch_limit > limit:
            terms = [t for t in clean_query.split() if len(t) >= 3][:4]
            if terms:
                like_clauses = []
                for term in terms:
                    escaped = f"%{_escape_like(term)}%"
                    like_clauses.append(KnowledgeBaseArticle.title.ilike(escaped, escape="\\"))
                    like_clauses.append(KnowledgeBaseArticle.content.ilike(escaped, escape="\\"))
                lexical_stmt = (
                    select(KnowledgeBaseArticle, similarity_expr)
                    .where(*filters, or_(*like_clauses))
                    .order_by(distance_expr.asc())
                    .limit(limit)
                )

        async with self.tenant_session(org_uuid) as session:
            vector_rows = (await session.execute(vector_stmt)).all()
            lexical_rows = (
                (await session.execute(lexical_stmt)).all() if lexical_stmt is not None else []
            )

        merged: list[tuple[KnowledgeBaseArticle, float]] = []
        seen_ids: set[uuid.UUID] = set()
        for article, score in [*vector_rows, *lexical_rows]:
            if article.id in seen_ids:
                continue
            seen_ids.add(article.id)
            merged.append((article, round(float(score), 6)))

        return [
            SearchResult(
                content=article.content,
                score=score,
                metadata={
                    "id": str(article.id),
                    "org_id": str(article.org_id),
                    "document_id": str(article.document_id),
                    "chunk_index": int(article.chunk_index),
                    "title": article.title,
                    "access_level": article.access_level,
                    "similarity_score": score,
                    "is_sibling": False,
                },
            )
            for article, score in merged
        ]

    async def expand_siblings(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        primary_hits: list[SearchResult],
        access_level: AccessLevel | None = None,
        sibling_window: int = 0,
    ) -> list[SearchResult]:
        """Expand primary hits with sibling chunks within authorized tiers."""
        if sibling_window <= 0 or not primary_hits:
            return primary_hits

        allowed_tiers = resolve_allowed_tiers(authorized_kb_tiers, access_level)
        if not allowed_tiers:
            return []

        org_uuid = _parse_uuid(org_id, field_name="org_id")
        range_conditions = []
        for hit in primary_hits:
            meta = hit.metadata or {}
            doc_raw = meta.get("document_id")
            idx_raw = meta.get("chunk_index")
            if doc_raw is None or idx_raw is None:
                continue
            doc_uuid = _parse_uuid(str(doc_raw), field_name="document_id")
            idx = int(idx_raw)
            range_conditions.append(
                and_(
                    KnowledgeBaseArticle.document_id == doc_uuid,
                    KnowledgeBaseArticle.chunk_index >= max(0, idx - sibling_window),
                    KnowledgeBaseArticle.chunk_index <= idx + sibling_window,
                )
            )

        if not range_conditions:
            return primary_hits

        stmt = (
            select(KnowledgeBaseArticle)
            .where(
                KnowledgeBaseArticle.org_id == org_uuid,
                KnowledgeBaseArticle.access_level.in_(allowed_tiers),
                or_(*range_conditions),
            )
            .order_by(
                KnowledgeBaseArticle.document_id.asc(),
                KnowledgeBaseArticle.chunk_index.asc(),
            )
        )

        async with self.tenant_session(org_uuid) as session:
            sibling_rows = list((await session.execute(stmt)).scalars().all())

        primary_scores: dict[str, float | None] = {}
        for hit in primary_hits:
            hit_id = str((hit.metadata or {}).get("id") or "")
            if hit_id:
                primary_scores[hit_id] = hit.score

        by_doc: dict[str, list[KnowledgeBaseArticle]] = {}
        for row in sibling_rows:
            by_doc.setdefault(str(row.document_id), []).append(row)

        ordered: list[SearchResult] = []
        emitted_ids: set[str] = set()
        for hit in primary_hits:
            meta = hit.metadata or {}
            doc_id_str = str(meta.get("document_id") or "")
            center_idx = int(meta.get("chunk_index") or 0)
            min_idx = max(0, center_idx - sibling_window)
            max_idx = center_idx + sibling_window
            for candidate in by_doc.get(doc_id_str, []):
                cid = str(candidate.id)
                if cid in emitted_ids:
                    continue
                if min_idx <= candidate.chunk_index <= max_idx:
                    emitted_ids.add(cid)
                    is_primary = cid in primary_scores
                    sim_score = primary_scores.get(cid) if is_primary else None
                    ordered.append(
                        SearchResult(
                            content=candidate.content,
                            score=sim_score,
                            metadata={
                                "id": cid,
                                "org_id": str(candidate.org_id),
                                "document_id": str(candidate.document_id),
                                "chunk_index": int(candidate.chunk_index),
                                "title": candidate.title,
                                "access_level": candidate.access_level,
                                "similarity_score": sim_score,
                                "is_sibling": not is_primary,
                            },
                        )
                    )
        return ordered

    async def close(self) -> None:
        if self._owns_engine:
            await self.engine.dispose()
