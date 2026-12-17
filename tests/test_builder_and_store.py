"""Unit tests for config, local embedder/reranker contracts, PgVectorStore, and RAGBuilder SDK."""

from __future__ import annotations

import math
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rag_builder.builder import RAGBuilder
from rag_builder.config import Config, normalize_async_postgres_url
from rag_builder.embed import SentenceTransformerEmbedder, normalize_vector
from rag_builder.models import Chunk, SearchResult
from rag_builder.rerank import CrossEncoderReranker
from rag_builder.store import KnowledgeBaseArticle, PgVectorStore, resolve_allowed_tiers

ORG_A = "11111111-1111-1111-1111-111111111111"
ORG_B = "22222222-2222-2222-2222-222222222222"


# ---------------------------------------------------------------------------
# Config & URL Normalization
# ---------------------------------------------------------------------------


def test_normalize_async_postgres_url_translates_scheme_and_sslmode() -> None:
    assert (
        normalize_async_postgres_url(
            "postgres://app_user:secret@db.internal:5432/support_ai_db?sslmode=require"
        )
        == "postgresql+asyncpg://app_user:secret@db.internal:5432/support_ai_db?ssl=require"
    )
    assert (
        normalize_async_postgres_url(
            "postgresql://app_user:secret@localhost:5433/support_ai_db?sslmode=disable"
        )
        == "postgresql+asyncpg://app_user:secret@localhost:5433/support_ai_db?ssl=disable"
    )


def test_config_defaults_and_use_rds_toggle(tmp_path: Path) -> None:
    rds_cfg = Config(
        _env_file=tmp_path / "missing.env",
        USE_RDS=True,
        DATABASE_URL="postgresql://app_user:pass@rds.internal:5432/support_ai_db?sslmode=require",
        LOCAL_DATABASE_URL="postgresql://app_user:pass@localhost:5433/support_ai_db",
    )
    assert (
        rds_cfg.database_url
        == "postgresql+asyncpg://app_user:pass@rds.internal:5432/support_ai_db?ssl=require"
    )

    cfg = Config(
        _env_file=tmp_path / "missing.env",
        USE_RDS=False,
        DATABASE_URL="postgresql://app_user:pass@rds.internal:5432/support_ai_db?sslmode=require",
        LOCAL_DATABASE_URL="postgresql://app_user:pass@localhost:5433/support_ai_db",
    )
    assert cfg.database_url == "postgresql+asyncpg://app_user:pass@localhost:5433/support_ai_db"
    assert (
        Config(
            _env_file=tmp_path / "missing.env",
            useRds="false",  # type: ignore[arg-type]
            DATABASE_URL="postgresql://app_user:pass@rds.internal:5432/support_ai_db",
            LOCAL_DATABASE_URL="postgresql://app_user:pass@localhost:5433/support_ai_db",
        ).database_url
        == "postgresql+asyncpg://app_user:pass@localhost:5433/support_ai_db"
    )
    assert cfg.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg.embedding_dim == 384
    assert cfg.rerank_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert cfg.db_pool_size == 5
    assert cfg.db_max_overflow == 5

    with pytest.raises(ValueError, match="INTERNAL_SERVICE_KEY"):
        Config(
            _env_file=tmp_path / "missing.env",
            environment="production",
            internal_service_key="dev-short",
            rag_service_token="valid-production-token-1234",
        )


# ---------------------------------------------------------------------------
# Embedder & Reranker Contracts
# ---------------------------------------------------------------------------


def test_normalize_vector_and_zero_norm_rejection() -> None:
    unit = normalize_vector([3.0, 4.0])
    assert unit == pytest.approx([0.6, 0.8])
    assert math.isclose(sum(v * v for v in unit), 1.0, rel_tol=1e-6)

    with pytest.raises(ValueError, match="zero-norm"):
        normalize_vector([0.0, 0.0, 0.0])


async def test_sentence_transformer_embedder_validates_dimension() -> None:
    class _FakeSTModel:
        def encode(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
            arr = np.zeros((len(texts), 384), dtype=np.float32)
            arr[:, 0] = 1.0
            return arr

    embedder = SentenceTransformerEmbedder()
    embedder._model = _FakeSTModel()
    vectors = await embedder.embed_texts(["refund policy", "api token reset"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    assert embedder.is_loaded is True

    query_vec = await embedder.embed_query("how do refunds work?")
    assert len(query_vec) == 384
    assert query_vec[0] == pytest.approx(1.0)

    class _WrongDimModel:
        def encode(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
            return np.ones((len(texts), 128), dtype=np.float32)

    bad_embedder = SentenceTransformerEmbedder(embedding_dim=384)
    bad_embedder._model = _WrongDimModel()
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        await bad_embedder.embed_texts(["oops"])


async def test_cross_encoder_reranker_preserves_cosine_score_and_falls_back() -> None:
    class _FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]], **_kwargs: Any) -> list[float]:
            assert len(pairs) == 2
            return [-1.5, 2.4]

    reranker = CrossEncoderReranker()
    reranker._model = _FakeCrossEncoder()

    c1 = SearchResult(
        content="Less relevant match",
        score=0.81,
        metadata={"title": "A", "chunk_index": 0},
    )
    c2 = SearchResult(
        content="Exact answer match",
        score=0.72,
        metadata={"title": "B", "chunk_index": 1},
    )

    ranked = await reranker.rerank("exact answer", [c1, c2], top_k=2)
    assert [item.content for item in ranked] == ["Exact answer match", "Less relevant match"]
    # Original cosine similarity score must remain intact for contract compatibility
    assert ranked[0].score == pytest.approx(0.72)
    assert ranked[1].score == pytest.approx(0.81)
    assert ranked[0].metadata["rerank_logit"] == pytest.approx(2.4)
    assert ranked[0].metadata["rerank_score"] > 0.9

    class _BrokenCrossEncoder:
        def predict(self, *_args: Any, **_kwargs: Any) -> list[float]:
            raise RuntimeError("inference error")

    reranker._model = _BrokenCrossEncoder()
    fallback = await reranker.rerank("exact answer", [c1, c2], top_k=2)
    assert [item.content for item in fallback] == ["Less relevant match", "Exact answer match"]


# ---------------------------------------------------------------------------
# PgVectorStore Unit Tests (Mock AsyncSession verifying RLS + SQL + siblings)
# ---------------------------------------------------------------------------


class _FakeExecuteResult:
    def __init__(
        self,
        *,
        rows: list[Any] | None = None,
        scalar_rows: list[Any] | None = None,
        rowcount: int = 0,
    ) -> None:
        self._rows = rows or []
        self._scalar_rows = scalar_rows or []
        self.rowcount = rowcount

    def all(self) -> list[Any]:
        return list(self._rows)

    def one_or_none(self) -> Any:
        if not self._rows:
            return None
        return self._rows[0]

    def scalars(self) -> _FakeExecuteResult:
        return self

    # Also support scalars().all()
    def __iter__(self):
        return iter(self._scalar_rows)


class _ScalarContainer:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def all(self) -> list[Any]:
        return list(self._items)


class _FakeAsyncSession:
    def __init__(self, execute_handler: Any) -> None:
        self.info: dict[str, Any] = {}
        self.executed: list[tuple[str, dict[str, Any] | None]] = []
        self.batches: list[list[KnowledgeBaseArticle]] = []
        self.flushes = 0
        self._execute_handler = execute_handler

    async def __aenter__(self) -> _FakeAsyncSession:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    @asynccontextmanager
    async def begin(self):
        yield self

    async def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> Any:
        stmt_text = str(stmt)
        self.executed.append((stmt_text, params))
        if "set_config('app.current_org_id'" in stmt_text:
            return _FakeExecuteResult()
        return self._execute_handler(stmt, params)

    def add_all(self, items: list[KnowledgeBaseArticle]) -> None:
        self.batches.append(list(items))

    async def flush(self) -> None:
        self.flushes += 1


class _FakeEngine:
    async def dispose(self) -> None:
        return None


def test_resolve_allowed_tiers_enforces_rbac() -> None:
    assert resolve_allowed_tiers(["public", "internal_staff", "unknown"]) == [
        "public",
        "internal_staff",
    ]
    assert resolve_allowed_tiers(["public", "internal_staff"], "public") == ["public"]
    with pytest.raises(PermissionError, match="admin_only"):
        resolve_allowed_tiers(["public", "internal_staff"], "admin_only")


async def test_pgvector_store_sets_local_rls_context_and_batches_chunks() -> None:
    sessions: list[_FakeAsyncSession] = []

    def handler(stmt: Any, _params: Any) -> _FakeExecuteResult:
        return _FakeExecuteResult(rowcount=0)

    store = PgVectorStore(
        "postgresql+asyncpg://app_user:app_pass@localhost:5432/support_ai_db",
        max_chunks_per_batch=2,
        engine=_FakeEngine(),  # type: ignore[arg-type]
    )

    def make_session() -> _FakeAsyncSession:
        s = _FakeAsyncSession(handler)
        sessions.append(s)
        return s

    store.session_factory = make_session  # type: ignore[assignment]

    doc_id = str(uuid.uuid4())
    chunks = [
        Chunk(
            content=f"Chunk body {i}",
            document_id=doc_id,
            chunk_index=i,
            title="T" * 300,
            access_level="public",
        )
        for i in range(5)
    ]
    embeddings = [[1.0] + [0.0] * 383 for _ in range(5)]

    written = await store.replace_document_chunks(
        org_id=ORG_A,
        document_id=doc_id,
        chunks=chunks,
        embeddings=embeddings,
        replace=True,
    )
    assert written == 5
    assert len(sessions) == 1
    session = sessions[0]
    assert session.info["org_id"] == ORG_A
    assert session.executed[0][0] == "SELECT set_config('app.current_org_id', :org_id, true)"
    assert session.executed[0][1] == {"org_id": ORG_A}
    assert "DELETE FROM knowledge_base_articles" in session.executed[1][0]
    assert [len(batch) for batch in session.batches] == [2, 2, 1]
    assert session.flushes == 3
    assert all(len(row.title) == 255 for batch in session.batches for row in batch)


async def test_pgvector_store_expand_siblings_marks_adjacent_chunks() -> None:
    doc_uuid = uuid.UUID("33333333-3333-3333-3333-333333333333")
    org_uuid = uuid.UUID(ORG_A)
    row0 = KnowledgeBaseArticle(
        id=uuid.uuid4(),
        org_id=org_uuid,
        document_id=doc_uuid,
        chunk_index=0,
        title="Guide",
        content="Chunk 0 context",
        access_level="public",
    )
    row1 = KnowledgeBaseArticle(
        id=uuid.uuid4(),
        org_id=org_uuid,
        document_id=doc_uuid,
        chunk_index=1,
        title="Guide",
        content="Chunk 1 matched hit",
        access_level="public",
    )
    row2 = KnowledgeBaseArticle(
        id=uuid.uuid4(),
        org_id=org_uuid,
        document_id=doc_uuid,
        chunk_index=2,
        title="Guide",
        content="Chunk 2 follow-up",
        access_level="public",
    )

    class _SiblingResult:
        def scalars(self) -> _ScalarContainer:
            return _ScalarContainer([row0, row1, row2])

    store = PgVectorStore(
        "postgresql+asyncpg://app_user:app_pass@localhost:5432/support_ai_db",
        engine=_FakeEngine(),  # type: ignore[arg-type]
    )
    store.session_factory = lambda: _FakeAsyncSession(lambda _s, _p: _SiblingResult())  # type: ignore[assignment]

    primary = SearchResult(
        content=row1.content,
        score=0.89,
        metadata={
            "id": str(row1.id),
            "org_id": ORG_A,
            "document_id": str(doc_uuid),
            "chunk_index": 1,
            "title": "Guide",
            "access_level": "public",
            "similarity_score": 0.89,
            "is_sibling": False,
        },
    )

    expanded = await store.expand_siblings(
        org_id=ORG_A,
        authorized_kb_tiers=["public"],
        primary_hits=[primary],
        sibling_window=1,
    )
    assert [item.metadata["chunk_index"] for item in expanded] == [0, 1, 2]
    assert expanded[0].score is None
    assert expanded[0].metadata["is_sibling"] is True
    assert expanded[1].score == pytest.approx(0.89)
    assert expanded[1].metadata["is_sibling"] is False
    assert expanded[2].score is None
    assert expanded[2].metadata["is_sibling"] is True


# ---------------------------------------------------------------------------
# RAGBuilder SDK End-to-End (with In-Memory Fake Store + Local Embedder/Reranker)
# ---------------------------------------------------------------------------


class _InMemoryStore:
    def __init__(self) -> None:
        self.rows: list[tuple[uuid.UUID, uuid.UUID, Chunk, list[float]]] = []

    async def health_check(self) -> bool:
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
        org_uuid = uuid.UUID(str(org_id))
        doc_uuid = uuid.UUID(str(document_id))
        if replace:
            self.rows = [r for r in self.rows if not (r[0] == org_uuid and r[1] == doc_uuid)]
        for chunk, vec in zip(chunks, embeddings, strict=True):
            self.rows.append((org_uuid, doc_uuid, chunk, vec))
        return len(chunks)

    async def delete_document(
        self, *, org_id: uuid.UUID | str, document_id: uuid.UUID | str
    ) -> int:
        org_uuid = uuid.UUID(str(org_id))
        doc_uuid = uuid.UUID(str(document_id))
        before = len(self.rows)
        self.rows = [r for r in self.rows if not (r[0] == org_uuid and r[1] == doc_uuid)]
        return before - len(self.rows)

    async def search(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: list[str],
        query_embedding: list[float],
        query_text: str | None = None,
        access_level: str | None = None,
        limit: int = 5,
        candidate_limit: int | None = None,
        min_similarity: float | None = None,
        document_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        org_uuid = uuid.UUID(str(org_id))
        allowed = resolve_allowed_tiers(authorized_kb_tiers, access_level)  # type: ignore[arg-type]
        hits: list[SearchResult] = []
        for row_org, row_doc, chunk, vec in self.rows:
            if row_org != org_uuid or chunk.access_level not in allowed:
                continue
            sim = float(sum(a * b for a, b in zip(query_embedding, vec, strict=True)))
            if min_similarity is not None and sim < min_similarity:
                continue
            hits.append(
                SearchResult(
                    content=chunk.content,
                    score=sim,
                    metadata={
                        "id": str(uuid.uuid5(row_doc, f"chunk-{chunk.chunk_index}")),
                        "org_id": str(row_org),
                        "document_id": str(row_doc),
                        "chunk_index": chunk.chunk_index,
                        "title": chunk.title,
                        "access_level": chunk.access_level,
                        "similarity_score": sim,
                        "is_sibling": False,
                    },
                )
            )
        hits.sort(key=lambda r: float(r.score or 0.0), reverse=True)
        return hits[: max(limit, candidate_limit or limit)]

    async def expand_siblings(
        self,
        *,
        primary_hits: list[SearchResult],
        **_kwargs: Any,
    ) -> list[SearchResult]:
        return primary_hits

    async def close(self) -> None:
        return None


class _FakeEmbedder:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim = 384
    is_loaded = True

    def warmup(self) -> None:
        return None

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 384
            lower = text.lower()
            vec[0] = 1.0 if "refund" in lower else 0.1
            vec[1] = 1.0 if "sso" in lower or "saml" in lower else 0.1
            vectors.append(normalize_vector(vec))
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        return (await self.embed_texts([query]))[0]


class _FakeReranker:
    model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    is_loaded = True

    def warmup(self) -> None:
        return None

    async def rerank(
        self, query: str, results: list[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        ranked = sorted(
            results,
            key=lambda r: (query.lower().split()[0] in r.content.lower(), r.score or 0.0),
            reverse=True,
        )
        return ranked[:top_k]


async def test_rag_builder_ingest_search_isolation_and_delete(tmp_path: Path) -> None:
    doc_a = tmp_path / "refunds.md"
    doc_a.write_text(
        "# Refund Policy\n\nAnnual subscriptions qualify for full refund within 14 days.\n",
        encoding="utf-8",
    )
    doc_b = tmp_path / "sso.md"
    doc_b.write_text(
        "# Internal SAML SSO\n\nConfigure SAML metadata URLs via admin portal.\n",
        encoding="utf-8",
    )

    cfg = Config(_env_file=tmp_path / "missing.env", rerank_enabled=True)
    builder = RAGBuilder(
        config=cfg,
        store=_InMemoryStore(),  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
    )

    doc_a_id = str(uuid.uuid4())
    res_a = await builder.ingest(doc_a, document_id=doc_a_id, org_id=ORG_A, access_level="public")
    assert res_a["chunks_created"] == 1

    doc_b_id = str(uuid.uuid4())
    await builder.ingest(doc_b, document_id=doc_b_id, org_id=ORG_A, access_level="internal_staff")

    # Public caller cannot see internal_staff doc
    pub_hits = await builder.search(
        query="saml metadata", org_id=ORG_A, authorized_kb_tiers=["public"], limit=5
    )
    assert all(hit.metadata["access_level"] == "public" for hit in pub_hits)

    # Different tenant sees zero results
    org_b_hits = await builder.search(
        query="refund", org_id=ORG_B, authorized_kb_tiers=["public", "internal_staff", "admin_only"]
    )
    assert org_b_hits == []

    # Staff caller searching refund hits refund doc
    staff_hits = await builder.search(
        query="refund policy",
        org_id=ORG_A,
        authorized_kb_tiers=["public", "internal_staff"],
        limit=2,
    )
    assert len(staff_hits) == 2
    assert staff_hits[0].metadata["document_id"] == doc_a_id

    assert await builder.delete_file(document_id=doc_a_id, org_id=ORG_A) == 1
    assert await builder.delete_file(document_id=doc_a_id, org_id=ORG_A) == 0
