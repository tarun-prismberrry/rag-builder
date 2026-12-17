"""FastAPI Option A microservice contract, HMAC/Bearer auth, RBAC, and lifecycle tests."""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import httpx

from rag_builder.app import create_app
from rag_builder.builder import RAGBuilder
from rag_builder.config import Config
from rag_builder.embed import normalize_vector
from rag_builder.models import Chunk, RagDocumentStatusResponse, SearchResult
from rag_builder.security import build_internal_signature
from rag_builder.store import resolve_allowed_tiers

ORG_A = "11111111-1111-1111-1111-111111111111"
ORG_B = "22222222-2222-2222-2222-222222222222"
ACTOR_A = "11111111-1111-1111-1111-aaaaaaaaaaa1"
ACTOR_B = "22222222-2222-2222-2222-bbbbbbbbbbb1"
INTERNAL_KEY = "unit-test-internal-service-key-0123456789"
SERVICE_TOKEN = "unit-test-rag-service-bearer-token"


class _FakeApiStore:
    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.rows: list[tuple[uuid.UUID, uuid.UUID, Chunk, list[float], datetime]] = []

    async def health_check(self) -> bool:
        if not self.healthy:
            raise RuntimeError("db down")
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
        now = datetime.now(timezone.utc)
        if replace:
            self.rows = [r for r in self.rows if not (r[0] == org_uuid and r[1] == doc_uuid)]
        for chunk, vec in zip(chunks, embeddings, strict=True):
            self.rows.append((org_uuid, doc_uuid, chunk, vec, now))
        return len(chunks)

    async def delete_document(
        self, *, org_id: uuid.UUID | str, document_id: uuid.UUID | str
    ) -> int:
        org_uuid = uuid.UUID(str(org_id))
        doc_uuid = uuid.UUID(str(document_id))
        before = len(self.rows)
        self.rows = [r for r in self.rows if not (r[0] == org_uuid and r[1] == doc_uuid)]
        return before - len(self.rows)

    async def list_documents(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        access_level: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[RagDocumentStatusResponse]:
        org_uuid = uuid.UUID(str(org_id))
        allowed = set(resolve_allowed_tiers(authorized_kb_tiers, access_level))  # type: ignore[arg-type]
        grouped: dict[uuid.UUID, list[tuple[Chunk, datetime]]] = {}
        for row_org, row_doc, chunk, _vec, ts in self.rows:
            if row_org == org_uuid and chunk.access_level in allowed:
                grouped.setdefault(row_doc, []).append((chunk, ts))

        docs = [
            RagDocumentStatusResponse(
                document_id=doc_id,
                org_id=org_uuid,
                title=items[0][0].title,
                access_level=items[0][0].access_level,
                status="completed",
                chunk_count=len(items),
                created_at=items[0][1],
                updated_at=items[-1][1],
            )
            for doc_id, items in grouped.items()
        ]
        return docs[offset : offset + limit]

    async def get_document(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        document_id: uuid.UUID | str,
    ) -> RagDocumentStatusResponse:
        org_uuid = uuid.UUID(str(org_id))
        doc_uuid = uuid.UUID(str(document_id))
        matches = [
            (chunk, ts)
            for row_org, row_doc, chunk, _vec, ts in self.rows
            if row_org == org_uuid and row_doc == doc_uuid
        ]
        if not matches:
            raise LookupError("Knowledge base document not found in this organization")
        tier = matches[0][0].access_level
        if tier not in authorized_kb_tiers:
            raise PermissionError(f"Permission denied: caller lacks access to '{tier}' KB tier")
        return RagDocumentStatusResponse(
            document_id=doc_uuid,
            org_id=org_uuid,
            title=matches[0][0].title,
            access_level=tier,
            status="completed",
            chunk_count=len(matches),
            created_at=matches[0][1],
            updated_at=matches[-1][1],
        )

    async def search(
        self,
        *,
        org_id: uuid.UUID | str,
        authorized_kb_tiers: Sequence[str],
        query_embedding: list[float],
        query_text: str | None = None,
        access_level: str | None = None,
        limit: int = 5,
        candidate_limit: int | None = None,
        min_similarity: float | None = None,
        document_ids: Sequence[uuid.UUID | str] | None = None,
    ) -> list[SearchResult]:
        org_uuid = uuid.UUID(str(org_id))
        allowed = set(resolve_allowed_tiers(authorized_kb_tiers, access_level))  # type: ignore[arg-type]
        results: list[SearchResult] = []
        for row_org, row_doc, chunk, vec, _ts in self.rows:
            if row_org != org_uuid or chunk.access_level not in allowed:
                continue
            sim = float(sum(a * b for a, b in zip(query_embedding, vec, strict=True)))
            if min_similarity is not None and sim < min_similarity:
                continue
            results.append(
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
        results.sort(key=lambda r: float(r.score or 0.0), reverse=True)
        return results[: max(limit, candidate_limit or limit)]

    async def expand_siblings(
        self,
        *,
        primary_hits: list[SearchResult],
        **_kwargs: Any,
    ) -> list[SearchResult]:
        return primary_hits

    async def close(self) -> None:
        return None


class _ControllableEmbedder:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim = 384
    is_loaded = True

    def __init__(self) -> None:
        self.gate: asyncio.Event | None = None
        self.entered = asyncio.Event()

    def warmup(self) -> None:
        return None

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self.gate is not None:
            self.entered.set()
            await self.gate.wait()
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 384
            lower = text.lower()
            vec[0] = 1.0 if "password" in lower or "reset" in lower else 0.1
            vec[1] = 1.0 if "billing" in lower or "invoice" in lower else 0.1
            vectors.append(normalize_vector(vec))
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        return (await self.embed_texts([query]))[0]


def _make_hmac_headers(
    *,
    method: str,
    url: str,
    body: bytes = b"",
    org_id: str = ORG_A,
    actor_id: str = ACTOR_A,
    tiers: str = "public,internal_staff",
    permissions: str = "kb.write,kb.delete,ticket.read:org",
    service_id: str = "agentic-backend",
    timestamp: int | None = None,
    request_id: str | None = None,
    secret: str = INTERNAL_KEY,
) -> dict[str, str]:
    ts = int(time.time()) if timestamp is None else timestamp
    req_id = request_id or str(uuid.uuid4())
    path = urlsplit(url).path
    sig = build_internal_signature(
        service_id=service_id,
        timestamp=ts,
        method=method,
        path=path,
        body=body,
        secret=secret,
        request_id=req_id,
    )
    return {
        "X-Service-Id": service_id,
        "X-Timestamp": str(ts),
        "X-Request-ID": req_id,
        "X-Service-Signature": sig,
        "X-Org-ID": org_id,
        "X-Actor-ID": actor_id,
        "X-Authorized-Tiers": tiers,
        "X-Permissions": permissions,
    }


def _build_test_app(
    tmp_path,
    *,
    healthy: bool = True,
    max_upload_bytes: int = 25 * 1024 * 1024,
    embedder: _ControllableEmbedder | None = None,
):
    cfg = Config(
        _env_file=tmp_path / "missing.env",
        redis_url=None,
        internal_service_key=INTERNAL_KEY,
        rag_service_token=SERVICE_TOKEN,
        max_upload_bytes=max_upload_bytes,
        rerank_enabled=False,
    )
    store = _FakeApiStore(healthy=healthy)
    emb = embedder or _ControllableEmbedder()
    builder = RAGBuilder(config=cfg, store=store, embedder=emb, reranker=None)  # type: ignore[arg-type]
    app = create_app(config=cfg, builder=builder)
    return app, builder, store, emb


async def test_health_endpoints_live_and_ready_failure(tmp_path) -> None:
    app, _, _, _ = _build_test_app(tmp_path, healthy=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://rag-test",
        ) as client:
            live = await client.get("/health/live")
            assert live.status_code == 200
            assert live.json() == {"status": "alive"}

            ready = await client.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json() == {"status": "ready"}

    unhealthy_app, _, _, _ = _build_test_app(tmp_path, healthy=False)
    async with unhealthy_app.router.lifespan_context(unhealthy_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=unhealthy_app),
            base_url="http://rag-test",
        ) as client:
            ready_fail = await client.get("/health/ready")
            assert ready_fail.status_code == 503
            body = ready_fail.json()
            assert body["error"]["code"] == "SERVICE_UNAVAILABLE"


async def test_hmac_security_skew_replay_and_rbac_enforcement(tmp_path) -> None:
    app, _, _, _ = _build_test_app(tmp_path, max_upload_bytes=1024)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://rag-test",
        ) as client:
            # Missing headers -> 401 canonical envelope
            unauth = await client.get("/v1/ingestion/documents")
            assert unauth.status_code == 401
            assert unauth.json()["error"]["code"] == "UNAUTHORIZED"

            # Expired timestamp -> 401
            stale_headers = _make_hmac_headers(
                method="GET",
                url="/v1/ingestion/documents?limit=10",
                timestamp=int(time.time()) - 300,
            )
            stale = await client.get("/v1/ingestion/documents?limit=10", headers=stale_headers)
            assert stale.status_code == 401

            # Valid GET request works, replay with exact same X-Request-ID fails
            good_headers = _make_hmac_headers(
                method="GET",
                url="/v1/ingestion/documents?limit=10",
            )
            ok = await client.get("/v1/ingestion/documents?limit=10", headers=good_headers)
            assert ok.status_code == 200
            assert ok.json() == {"documents": []}

            replay = await client.get("/v1/ingestion/documents?limit=10", headers=good_headers)
            assert replay.status_code == 401
            assert "Replayed" in replay.json()["error"]["message"]

            # Missing kb.write permission -> 403
            built_req = client.build_request(
                "POST",
                "/v1/ingestion/documents",
                files={"file": ("doc.txt", b"hello world", "text/plain")},
                data={"access_level": "public"},
            )
            await built_req.aread()
            no_write_headers = _make_hmac_headers(
                method="POST",
                url="/v1/ingestion/documents",
                body=built_req.content,
                permissions="ticket.read:org",
            )
            built_req.headers.update(no_write_headers)
            forbidden = await client.send(built_req)
            assert forbidden.status_code == 403
            assert forbidden.json()["error"]["code"] == "FORBIDDEN"

            # Oversized upload (>1024 bytes) -> 413
            big_req = client.build_request(
                "POST",
                "/v1/ingestion/documents",
                files={"file": ("huge.txt", b"x" * 2048, "text/plain")},
                data={"access_level": "public"},
            )
            await big_req.aread()
            big_req.headers.update(
                _make_hmac_headers(
                    method="POST",
                    url="/v1/ingestion/documents",
                    body=big_req.content,
                )
            )
            too_large = await client.send(big_req)
            assert too_large.status_code == 413
            assert too_large.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

            # Unsupported extension -> 422
            bad_ext_req = client.build_request(
                "POST",
                "/v1/ingestion/documents",
                files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
                data={"access_level": "public"},
            )
            await bad_ext_req.aread()
            bad_ext_req.headers.update(
                _make_hmac_headers(
                    method="POST",
                    url="/v1/ingestion/documents",
                    body=bad_ext_req.content,
                )
            )
            bad_ext = await client.send(bad_ext_req)
            assert bad_ext.status_code == 422
            assert bad_ext.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_end_to_end_ingestion_conflict_retrieval_isolation_and_delete(tmp_path) -> None:
    embedder = _ControllableEmbedder()
    embedder.gate = asyncio.Event()
    app, _, _, _ = _build_test_app(tmp_path, embedder=embedder)

    doc_uuid = str(uuid.uuid4())
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://rag-test",
        ) as client:
            # 1. Start async upload -> 202
            upload_req = client.build_request(
                "POST",
                "/v1/ingestion/documents",
                files={
                    "file": (
                        "reset.md",
                        b"# Password Reset\n\nUse the self-service portal to reset passwords.\n",
                        "text/markdown",
                    )
                },
                data={
                    "access_level": "public",
                    "title": "Password Guide",
                    "document_id": doc_uuid,
                },
            )
            await upload_req.aread()
            upload_req.headers.update(
                _make_hmac_headers(
                    method="POST",
                    url="/v1/ingestion/documents",
                    body=upload_req.content,
                )
            )
            upload_resp = await client.send(upload_req)
            assert upload_resp.status_code == 202
            job_payload = upload_resp.json()
            job_id = job_payload["job_id"]
            assert job_payload["document_id"] == doc_uuid
            assert job_payload["status"] in {"queued", "processing"}

            # Wait until background task holds ingestion lock inside embedder
            await asyncio.wait_for(embedder.entered.wait(), timeout=2.0)

            # 2. DELETE while job is still running -> 409 Conflict
            del_conflict_headers = _make_hmac_headers(
                method="DELETE",
                url=f"/v1/ingestion/documents/{doc_uuid}",
            )
            del_conflict = await client.delete(
                f"/v1/ingestion/documents/{doc_uuid}",
                headers=del_conflict_headers,
            )
            assert del_conflict.status_code == 409
            assert del_conflict.json()["error"]["code"] == "CONFLICT"

            # Release embedder so ingestion finishes
            embedder.gate.set()

            # 3. Poll job status until completed
            final_job: dict[str, Any] = {}
            for _ in range(40):
                poll_headers = _make_hmac_headers(
                    method="GET",
                    url=f"/v1/ingestion/jobs/{job_id}",
                    permissions="ticket.read:org",
                )
                poll_resp = await client.get(f"/v1/ingestion/jobs/{job_id}", headers=poll_headers)
                assert poll_resp.status_code == 200
                final_job = poll_resp.json()
                if final_job["status"] == "completed":
                    break
                await asyncio.sleep(0.02)

            assert final_job["status"] == "completed"
            assert final_job["chunks_created"] == 1
            assert final_job["title"] == "Password Guide"

            # 4. Cross-tenant job poll blocked -> 404
            cross_job_headers = _make_hmac_headers(
                method="GET",
                url=f"/v1/ingestion/jobs/{job_id}",
                org_id=ORG_B,
                actor_id=ACTOR_B,
                permissions="ticket.read:org",
            )
            cross_job = await client.get(f"/v1/ingestion/jobs/{job_id}", headers=cross_job_headers)
            assert cross_job.status_code == 404

            # 5. List & get document
            list_resp = await client.get(
                "/v1/ingestion/documents",
                headers=_make_hmac_headers(method="GET", url="/v1/ingestion/documents"),
            )
            assert list_resp.status_code == 200
            docs = list_resp.json()["documents"]
            assert len(docs) == 1
            assert docs[0]["document_id"] == doc_uuid
            assert docs[0]["status"] == "completed"

            # 6. Orchestrator Bearer auth retrieval (HttpKnowledgeRetriever headers, NO HMAC)
            retrieve_body = json.dumps(
                {"query": "how to reset password", "limit": 5}
            ).encode("utf-8")
            orch_resp = await client.post(
                "/v1/kb/retrieve",
                content=retrieve_body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {SERVICE_TOKEN}",
                    "X-Org-ID": ORG_A,
                    "X-Authorized-Tiers": "public",
                },
            )
            assert orch_resp.status_code == 200
            hits = orch_resp.json()["results"]
            assert len(hits) == 1
            assert hits[0]["document_id"] == doc_uuid
            assert hits[0]["access_level"] == "public"
            assert isinstance(hits[0]["similarity_score"], float)
            assert math.isfinite(hits[0]["similarity_score"])

            # Bad Bearer token rejected
            bad_bearer = await client.post(
                "/v1/kb/retrieve",
                content=retrieve_body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer wrong-token",
                    "X-Org-ID": ORG_A,
                    "X-Authorized-Tiers": "public",
                },
            )
            assert bad_bearer.status_code == 401

            # Tier escalation on retrieve -> 403
            esc_body = json.dumps(
                {"query": "reset password", "limit": 5, "access_level": "admin_only"}
            ).encode("utf-8")
            escalated = await client.post(
                "/v1/kb/retrieve",
                content=esc_body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {SERVICE_TOKEN}",
                    "X-Org-ID": ORG_A,
                    "X-Authorized-Tiers": "public",
                },
            )
            assert escalated.status_code == 403

            # Cross-tenant retrieve returns empty results
            org_b_resp = await client.post(
                "/v1/kb/retrieve",
                content=retrieve_body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {SERVICE_TOKEN}",
                    "X-Org-ID": ORG_B,
                    "X-Authorized-Tiers": "public,internal_staff,admin_only",
                },
            )
            assert org_b_resp.status_code == 200
            assert org_b_resp.json()["results"] == []

            # 7. Delete document -> 200, and subsequent GET returns 404 (not stale completed job)
            del_resp = await client.delete(
                f"/v1/ingestion/documents/{doc_uuid}",
                headers=_make_hmac_headers(
                    method="DELETE",
                    url=f"/v1/ingestion/documents/{doc_uuid}",
                ),
            )
            assert del_resp.status_code == 200
            assert del_resp.json() == {
                "status": "deleted",
                "document_id": doc_uuid,
                "chunks_deleted": 1,
            }

            after_del_get = await client.get(
                f"/v1/ingestion/documents/{doc_uuid}",
                headers=_make_hmac_headers(method="GET", url=f"/v1/ingestion/documents/{doc_uuid}"),
            )
            assert after_del_get.status_code == 404
