"""Opt-in live integration tests requiring downloaded HF models and/or PostgreSQL pgvector."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from rag_builder.builder import RAGBuilder
from rag_builder.config import Config
from rag_builder.embed import SentenceTransformerEmbedder
from rag_builder.models import SearchResult
from rag_builder.rerank import CrossEncoderReranker
from rag_builder.store import PgVectorStore


@pytest.mark.live
async def test_live_minilm_embedder_and_cross_encoder_reranker() -> None:
    embedder = SentenceTransformerEmbedder()
    vectors = await embedder.embed_texts(
        [
            "Customers can reset their password via Account Settings > Security.",
            "Enterprise invoices are issued on the first business day of every month.",
        ]
    )
    assert len(vectors) == 2
    assert len(vectors[0]) == 384

    reranker = CrossEncoderReranker()
    candidates = [
        SearchResult(
            content="Enterprise invoices are issued on the first business day of every month.",
            score=0.5,
            metadata={"title": "Billing"},
        ),
        SearchResult(
            content="Customers can reset their password via Account Settings > Security.",
            score=0.45,
            metadata={"title": "Password Help"},
        ),
    ]
    ranked = await reranker.rerank("how do i reset my password?", candidates, top_k=2)
    assert "reset their password" in ranked[0].content


@pytest.mark.live
async def test_live_pgvector_app_user_rls_roundtrip(tmp_path: Path) -> None:
    explicit_url = os.getenv("LIVE_DATABASE_URL")
    if explicit_url:
        cfg = Config(_env_file=tmp_path / "missing.env", database_url=explicit_url, use_rds=True)
    else:
        cfg = Config()
        host = (urlsplit(cfg.database_url).hostname or "").lower()
        if host not in {"localhost", "127.0.0.1", "postgres", "::1"}:
            pytest.skip(
                "Skipping live DB test on non-local host; "
                "set LIVE_DATABASE_URL explicitly to opt in"
            )

    sample = tmp_path / "live-rls.md"
    sample.write_text(
        "# Live RLS Check\n\nPgvector enforces tenant row isolation via app_user.\n",
        encoding="utf-8",
    )

    org_a = os.getenv("LIVE_ORG_ID", "11111111-1111-1111-1111-111111111111")
    org_b = os.getenv("LIVE_OTHER_ORG_ID", "22222222-2222-2222-2222-222222222222")
    doc_id = str(uuid.uuid4())

    store = PgVectorStore(cfg.database_url, pool_size=2, max_overflow=1)
    builder = RAGBuilder(config=cfg, store=store)
    created_rows = False
    try:
        if not explicit_url:
            try:
                await builder.health_check()
            except Exception as exc:
                pytest.skip(
                    f"Local PostgreSQL/pgvector unreachable ({type(exc).__name__}); "
                    "start Docker pgvector or set LIVE_DATABASE_URL"
                )

        ingested = await builder.ingest(
            sample, document_id=doc_id, org_id=org_a, access_level="public"
        )
        assert ingested["chunks_created"] >= 1
        created_rows = True

        hits_a = await builder.search(
            query="tenant row isolation",
            org_id=org_a,
            authorized_kb_tiers=["public"],
            limit=5,
            document_ids=[doc_id],
        )
        assert len(hits_a) >= 1
        assert all(hit.metadata["document_id"] == doc_id for hit in hits_a)

        # Org B may have its own seeded KB rows, so verify zero cross-tenant leakage of doc_id
        hits_b_all = await builder.search(
            query="tenant row isolation",
            org_id=org_b,
            authorized_kb_tiers=["public", "internal_staff", "admin_only"],
            limit=10,
        )
        assert all(hit.metadata["document_id"] != doc_id for hit in hits_b_all)
        assert all(
            "Pgvector enforces tenant row isolation" not in hit.content for hit in hits_b_all
        )

        hits_b_doc = await builder.search(
            query="tenant row isolation",
            org_id=org_b,
            authorized_kb_tiers=["public", "internal_staff", "admin_only"],
            limit=5,
            document_ids=[doc_id],
        )
        assert hits_b_doc == []

        with pytest.raises(LookupError):
            await builder.get_document(
                org_id=org_b,
                authorized_kb_tiers=["public", "internal_staff", "admin_only"],
                document_id=doc_id,
            )
        assert await builder.delete_file(document_id=doc_id, org_id=org_b) == 0

        deleted = await builder.delete_file(document_id=doc_id, org_id=org_a)
        assert deleted >= 1
        created_rows = False
    finally:
        if created_rows:
            await builder.delete_file(document_id=doc_id, org_id=org_a)
        await builder.close()
