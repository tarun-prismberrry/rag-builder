"""RAGBuilder SDK orchestrating local parsing, embedding, pgvector RLS storage, and reranking."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag_builder.chunker import chunk_document
from rag_builder.config import Config
from rag_builder.embed import SentenceTransformerEmbedder, TextEmbedder
from rag_builder.models import (
    VALID_ACCESS_LEVELS,
    AccessLevel,
    Chunk,
    RagDocumentStatusResponse,
    SearchResult,
)
from rag_builder.processors import ProcessorRegistry, default_registry
from rag_builder.rerank import CrossEncoderReranker, ResultReranker
from rag_builder.store import PgVectorStore


class RAGBuilder:
    """
    Tenant-isolated RAG Builder SDK backed by PostgreSQL pgvector (app_user RLS),
    all-MiniLM-L6-v2 embeddings (384-d), and free local cross-encoder reranking.
    """

    def __init__(
        self,
        config: Config | None = None,
        *,
        registry: ProcessorRegistry | None = None,
        store: PgVectorStore | None = None,
        embedder: TextEmbedder | None = None,
        reranker: ResultReranker | None = None,
    ) -> None:
        self.config = config or Config()
        self.registry = registry or default_registry
        self.store = store or PgVectorStore(
            database_url=self.config.database_url,
            pool_size=self.config.db_pool_size,
            max_overflow=self.config.db_max_overflow,
            embedding_dim=self.config.embedding_dim,
            max_chunks_per_batch=self.config.max_chunks_per_db_batch,
        )
        self.embedder: TextEmbedder = embedder or SentenceTransformerEmbedder(
            model_name=self.config.embedding_model,
            embedding_dim=self.config.embedding_dim,
            batch_size=self.config.embedding_batch_size,
        )
        if reranker is not None:
            self.reranker: ResultReranker | None = reranker
        elif self.config.rerank_enabled and self.config.rerank_model:
            self.reranker = CrossEncoderReranker(model_name=self.config.rerank_model)
        else:
            self.reranker = None

    def warmup_models(self) -> None:
        """Eagerly load local embedding and reranking models."""
        self.embedder.warmup()
        if self.reranker is not None:
            self.reranker.warmup()

    def _resolve_file(self, path: str | Path) -> Path:
        resolved = Path(path)
        if resolved.is_dir():
            supported = self.registry.supported_extensions()
            files = [
                f for f in resolved.rglob("*") if f.is_file() and f.suffix.lower() in supported
            ]
            if len(files) != 1:
                raise ValueError(
                    "Directory ingestion requires exactly 1 supported file; "
                    f"found {len(files)} in '{resolved}'"
                )
            return files[0]
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: '{resolved}'")
        return resolved

    async def build_chunks_for_file(
        self,
        *,
        path: str | Path,
        document_id: uuid.UUID | str,
        org_id: uuid.UUID | str,
        access_level: AccessLevel = "public",
        title: str | None = None,
    ) -> list[Chunk]:
        """Parse and chunk a local document file without writing to DB."""
        if access_level not in VALID_ACCESS_LEVELS:
            raise ValueError(f"Invalid access_level={access_level!r}")

        file_path = self._resolve_file(path)
        parsed = await asyncio.to_thread(self.registry.process, file_path, self.config)
        chunks = chunk_document(
            document=parsed,
            document_id=str(document_id),
            max_tokens=self.config.chunk_max_tokens,
            overlap_tokens=self.config.chunk_overlap_tokens,
            access_level=access_level,
            title_override=title,
        )
        for chunk in chunks:
            chunk.tenant_id = str(org_id)
        return chunks

    async def ingest(
        self,
        path: str | Path,
        *,
        document_id: uuid.UUID | str | None = None,
        org_id: uuid.UUID | str,
        access_level: AccessLevel = "public",
        title: str | None = None,
        replace: bool = True,
    ) -> dict[str, Any]:
        """Parse, chunk, embed (all-MiniLM-L6-v2), and atomically store in pgvector."""
        doc_uuid = uuid.UUID(str(document_id)) if document_id else uuid.uuid4()
        org_uuid = uuid.UUID(str(org_id))

        chunks = await self.build_chunks_for_file(
            path=path,
            document_id=doc_uuid,
            org_id=org_uuid,
            access_level=access_level,
            title=title,
        )
        if not chunks:
            raise ValueError("No text chunks could be extracted from document")

        texts_to_embed = [
            str(chunk.metadata.get("embedding_text") or chunk.content) for chunk in chunks
        ]
        embeddings = await self.embedder.embed_texts(texts_to_embed)

        chunks_written = await self.store.replace_document_chunks(
            org_id=org_uuid,
            document_id=doc_uuid,
            chunks=chunks,
            embeddings=embeddings,
            replace=replace,
        )
        return {
            "document_id": str(doc_uuid),
            "org_id": str(org_uuid),
            "title": chunks[0].title,
            "access_level": access_level,
            "chunks_created": chunks_written,
        }

    async def delete_file(
        self,
        *,
        document_id: uuid.UUID | str,
        org_id: uuid.UUID | str,
    ) -> int:
        """Delete all chunks for a document within org_id."""
        return await self.store.delete_document(org_id=org_id, document_id=document_id)

    async def list_documents(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        access_level: AccessLevel | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[RagDocumentStatusResponse]:
        return await self.store.list_documents(
            org_id=org_id,
            authorized_kb_tiers=authorized_kb_tiers,
            access_level=access_level,
            limit=limit,
            offset=offset,
        )

    async def get_document(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        document_id: uuid.UUID | str,
    ) -> RagDocumentStatusResponse:
        return await self.store.get_document(
            org_id=org_id,
            authorized_kb_tiers=authorized_kb_tiers,
            document_id=document_id,
        )

    async def search(
        self,
        *,
        query: str,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        limit: int = 5,
        access_level: AccessLevel | None = None,
        min_similarity: float | None = None,
        sibling_window: int | None = None,
        use_rerank: bool | None = None,
        document_ids: Sequence[uuid.UUID | str] | None = None,
    ) -> list[SearchResult]:
        """Embed query, retrieve tenant/tier-scoped pgvector candidates, rerank, and expand."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query must not be empty")

        should_rerank = (
            self.reranker is not None
            and (self.config.rerank_enabled if use_rerank is None else use_rerank)
        )
        candidate_limit = (
            min(100, limit * self.config.rerank_candidate_multiplier)
            if should_rerank
            else limit
        )

        query_embedding = await self.embedder.embed_query(clean_query)
        candidates = await self.store.search(
            org_id=org_id,
            authorized_kb_tiers=authorized_kb_tiers,
            query_embedding=query_embedding,
            query_text=clean_query,
            access_level=access_level,
            limit=limit,
            candidate_limit=candidate_limit,
            min_similarity=min_similarity,
            document_ids=document_ids,
        )

        if should_rerank and self.reranker is not None and len(candidates) > 1:
            ranked = await self.reranker.rerank(clean_query, candidates, top_k=limit)
        else:
            ranked = candidates[:limit]

        effective_window = (
            self.config.default_sibling_window if sibling_window is None else sibling_window
        )
        if effective_window > 0 and ranked:
            return await self.store.expand_siblings(
                org_id=org_id,
                authorized_kb_tiers=authorized_kb_tiers,
                primary_hits=ranked,
                access_level=access_level,
                sibling_window=effective_window,
            )
        return ranked

    async def health_check(self) -> bool:
        return await self.store.health_check()

    async def close(self) -> None:
        await self.store.close()

    async def __aenter__(self) -> RAGBuilder:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()
