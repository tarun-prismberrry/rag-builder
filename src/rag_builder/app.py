"""FastAPI Option A microservice entrypoint for RAG Builder (CONTRACTS.md v4.1)."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_builder.builder import RAGBuilder
from rag_builder.config import Config, get_settings
from rag_builder.jobs import (
    IngestionJobStore,
    InMemoryIngestionJobStore,
    RedisIngestionJobStore,
    job_to_document_status,
)
from rag_builder.models import (
    VALID_ACCESS_LEVELS,
    AccessLevel,
    ErrorBody,
    ErrorEnvelope,
    HealthResponse,
    RagDeleteDocumentResponse,
    RagDocumentListResponse,
    RagDocumentStatusResponse,
    RagIngestionJobResponse,
    RetrieveRequest,
    RetrieveResponse,
    RetrieveResultItem,
)
from rag_builder.security import (
    CallerContext,
    InMemoryReplayGuard,
    RedisReplayGuard,
    ReplayGuard,
    ServiceAuthError,
    authenticate_ingestion_request,
    authenticate_retrieve_request,
)
from rag_builder.store import resolve_allowed_tiers

logger = logging.getLogger(__name__)

_HTTP_STATUS_CODES: dict[int, str] = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    422: "VALIDATION_ERROR",
    503: "SERVICE_UNAVAILABLE",
}
_MULTIPART_OVERHEAD_BYTES = 128 * 1024


def _error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: Any = None,
) -> JSONResponse:
    envelope = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details))
    return JSONResponse(status_code=status_code, content=envelope.model_dump())


async def _read_raw_body_bounded(request: Request, *, max_bytes: int) -> bytes:
    """Check Content-Length and read raw body bytes cleanly before form parsing."""
    raw_len = request.headers.get("content-length")
    if raw_len is not None:
        try:
            if int(raw_len) > max_bytes:
                raise ServiceAuthError(
                    413,
                    "PAYLOAD_TOO_LARGE",
                    f"Request payload exceeds maximum allowed size of {max_bytes} bytes",
                )
        except ValueError:
            pass

    raw_body = await request.body()
    if len(raw_body) > max_bytes:
        raise ServiceAuthError(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Request payload exceeds maximum allowed size of {max_bytes} bytes",
        )
    return raw_body


def _resolve_upload_extension(filename: str, content_type: str, supported: set[str]) -> str:
    ext = Path(filename or "").suffix.lower()
    if not ext and content_type.split(";")[0].strip().lower() == "application/pdf":
        ext = ".pdf"
    if ext not in supported:
        supported_list = ", ".join(sorted(supported))
        raise ServiceAuthError(
            422,
            "VALIDATION_ERROR",
            f"Unsupported file extension '{ext or '<none>'}'. Supported: {supported_list}",
        )
    return ext


def _sanitize_doc_filename(document_id: uuid.UUID, ext: str) -> str:
    return f"{document_id}{ext}"


async def _run_ingestion_job(
    *,
    app: FastAPI,
    job_id: uuid.UUID,
    org_id: uuid.UUID,
    document_id: uuid.UUID,
    access_level: AccessLevel,
    title: str | None,
    temp_dir: str,
    file_path: Path,
) -> None:
    builder: RAGBuilder = app.state.builder
    job_store: IngestionJobStore = app.state.job_store
    config: Config = app.state.config

    try:
        await job_store.update_job(
            job_id,
            status="processing",
            ttl_seconds=config.job_ttl_seconds,
        )
        result = await builder.ingest(
            file_path,
            document_id=document_id,
            org_id=org_id,
            access_level=access_level,
            title=title,
            replace=True,
        )
        await job_store.update_job(
            job_id,
            status="completed",
            title=result["title"],
            chunks_created=int(result["chunks_created"]),
            ttl_seconds=config.job_ttl_seconds,
        )
    except Exception as exc:
        logger.exception("Ingestion job %s failed for doc=%s", job_id, document_id)
        await job_store.update_job(
            job_id,
            status="failed",
            error_message=str(exc)[:500] or type(exc).__name__,
            ttl_seconds=config.job_ttl_seconds,
        )
    finally:
        try:
            await job_store.release_document_lock(
                org_id=org_id,
                document_id=document_id,
                job_id=job_id,
            )
        except Exception:
            logger.warning("Failed releasing ingestion lock for job %s", job_id)
        shutil.rmtree(temp_dir, ignore_errors=True)


def create_app(
    *,
    config: Config | None = None,
    builder: RAGBuilder | None = None,
    job_store: IngestionJobStore | None = None,
    replay_guard: ReplayGuard | None = None,
    redis_client: Any = None,
) -> FastAPI:
    """Create and configure the Option A FastAPI RAG microservice."""
    resolved_config = config or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        owns_builder = builder is None
        owns_redis = False
        active_redis = redis_client

        if active_redis is None and resolved_config.redis_url:
            import redis.asyncio as aioredis

            active_redis = aioredis.from_url(resolved_config.redis_url, decode_responses=False)
            owns_redis = True

        active_builder = builder or RAGBuilder(config=resolved_config)
        active_job_store: IngestionJobStore = job_store or (
            RedisIngestionJobStore(active_redis)
            if active_redis is not None
            else InMemoryIngestionJobStore()
        )
        active_replay_guard: ReplayGuard = replay_guard or (
            RedisReplayGuard(active_redis)
            if active_redis is not None
            else InMemoryReplayGuard()
        )

        application.state.config = resolved_config
        application.state.builder = active_builder
        application.state.job_store = active_job_store
        application.state.replay_guard = active_replay_guard
        application.state.redis_client = active_redis
        application.state.background_tasks = set()

        if resolved_config.preload_models:
            await asyncio.to_thread(active_builder.warmup_models)

        try:
            yield
        finally:
            pending = list(application.state.background_tasks)
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if owns_builder:
                await active_builder.close()
            if owns_redis and active_redis is not None and hasattr(active_redis, "aclose"):
                await active_redis.aclose()

    application = FastAPI(
        title="RAG Builder Option A Microservice",
        description=(
            "Multi-tenant Knowledge Base ingestion & retrieval service backed by "
            "PostgreSQL pgvector (app_user RLS), all-MiniLM-L6-v2, and local reranking"
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    @application.exception_handler(ServiceAuthError)
    async def service_auth_error_handler(_request: Request, exc: ServiceAuthError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message)

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        code = _HTTP_STATUS_CODES.get(exc.status_code, "INTERNAL_ERROR")
        message = str(exc.detail)
        details = None
        if isinstance(exc.detail, dict):
            code = str(exc.detail.get("code", code))
            message = str(exc.detail.get("message", message))
            details = exc.detail.get("details", None)
        return _error_response(exc.status_code, code, message, details=details)

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "VALIDATION_ERROR",
            "Request validation failed",
            details=jsonable_encoder(exc.errors()),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in RAG service: %s", type(exc).__name__)
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_ERROR",
            "Internal RAG service error",
        )

    # -----------------------------------------------------------------------
    # Health Probes (CONTRACTS.md §3.C)
    # -----------------------------------------------------------------------

    @application.get("/health/live", response_model=HealthResponse, status_code=200)
    async def health_live() -> HealthResponse:
        return HealthResponse(status="alive")

    @application.get("/health/ready", response_model=HealthResponse, status_code=200)
    async def health_ready(request: Request) -> HealthResponse:
        active_builder: RAGBuilder = request.app.state.builder
        active_redis = request.app.state.redis_client
        try:
            await active_builder.health_check()
        except Exception as exc:
            raise ServiceAuthError(
                503,
                "SERVICE_UNAVAILABLE",
                f"PostgreSQL unavailable: {type(exc).__name__}",
            ) from exc

        if active_redis is not None:
            try:
                pong = await active_redis.ping()
                if not pong:
                    raise RuntimeError("Redis ping returned falsy")
            except Exception as exc:
                raise ServiceAuthError(
                    503,
                    "SERVICE_UNAVAILABLE",
                    f"Redis unavailable: {type(exc).__name__}",
                ) from exc

        return HealthResponse(status="ready")

    # -----------------------------------------------------------------------
    # Ingestion & Document Lifecycle Endpoints (Option A Backend Gateway)
    # -----------------------------------------------------------------------

    @application.post(
        "/v1/ingestion/documents",
        response_model=RagIngestionJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def upload_document(request: Request) -> RagIngestionJobResponse:
        cfg: Config = request.app.state.config
        active_builder: RAGBuilder = request.app.state.builder
        active_job_store: IngestionJobStore = request.app.state.job_store
        active_replay_guard: ReplayGuard = request.app.state.replay_guard

        raw_body = await _read_raw_body_bounded(
            request,
            max_bytes=cfg.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES,
        )
        caller: CallerContext = await authenticate_ingestion_request(
            request,
            raw_body=raw_body,
            config=cfg,
            replay_guard=active_replay_guard,
        )
        if not caller.has_any_permission("kb.write", "role.manage"):
            raise ServiceAuthError(
                403,
                "FORBIDDEN",
                "Permission denied: 'kb.write' or 'role.manage' is required to upload documents",
            )

        form = await request.form()
        try:
            uploaded = form.get("file")
            if not isinstance(uploaded, UploadFile):
                raise ServiceAuthError(422, "VALIDATION_ERROR", "Missing multipart 'file' upload")

            raw_access_level = str(form.get("access_level") or "public").strip()
            if raw_access_level not in VALID_ACCESS_LEVELS:
                raise ServiceAuthError(
                    422,
                    "VALIDATION_ERROR",
                    f"Invalid access_level '{raw_access_level}'",
                )
            access_level: AccessLevel = raw_access_level  # type: ignore[assignment]

            raw_title = form.get("title")
            clean_title = str(raw_title).strip()[:255] if raw_title is not None else ""
            if not clean_title:
                clean_title = Path(uploaded.filename or "document").stem[:255] or "KB Document"

            raw_doc_id = form.get("document_id")
            if raw_doc_id is not None and str(raw_doc_id).strip():
                try:
                    doc_uuid = uuid.UUID(str(raw_doc_id).strip())
                except ValueError as exc:
                    raise ServiceAuthError(
                        422, "VALIDATION_ERROR", "Malformed 'document_id' UUID"
                    ) from exc
            else:
                doc_uuid = uuid.uuid4()

            ext = _resolve_upload_extension(
                uploaded.filename or "",
                uploaded.content_type or "",
                active_builder.registry.supported_extensions(),
            )
            file_bytes = await uploaded.read()
        finally:
            await form.close()

        if not file_bytes:
            raise ServiceAuthError(422, "VALIDATION_ERROR", "Uploaded file is empty")
        if len(file_bytes) > cfg.max_upload_bytes:
            raise ServiceAuthError(
                413,
                "PAYLOAD_TOO_LARGE",
                f"Uploaded file exceeds maximum allowed size of {cfg.max_upload_bytes} bytes",
            )

        job_uuid = uuid.uuid4()
        acquired = await active_job_store.try_acquire_document_lock(
            org_id=caller.org_id,
            document_id=doc_uuid,
            job_id=job_uuid,
        )
        if not acquired:
            raise ServiceAuthError(
                409,
                "CONFLICT",
                "Active ingestion job in progress for this document",
            )

        temp_dir = tempfile.mkdtemp(prefix="rag-ingest-")
        file_path = Path(temp_dir) / _sanitize_doc_filename(doc_uuid, ext)
        try:
            await asyncio.to_thread(file_path.write_bytes, file_bytes)
            now = datetime.now(timezone.utc)
            job = RagIngestionJobResponse(
                job_id=job_uuid,
                document_id=doc_uuid,
                org_id=caller.org_id,
                status="queued",
                access_level=access_level,
                title=clean_title,
                chunks_created=0,
                error_message=None,
                created_at=now,
                updated_at=now,
            )
            await active_job_store.create_job(job, ttl_seconds=cfg.job_ttl_seconds)

            task = asyncio.create_task(
                _run_ingestion_job(
                    app=request.app,
                    job_id=job_uuid,
                    org_id=caller.org_id,
                    document_id=doc_uuid,
                    access_level=access_level,
                    title=clean_title,
                    temp_dir=temp_dir,
                    file_path=file_path,
                )
            )
            request.app.state.background_tasks.add(task)
            task.add_done_callback(request.app.state.background_tasks.discard)
            return job
        except Exception:
            await active_job_store.release_document_lock(
                org_id=caller.org_id,
                document_id=doc_uuid,
                job_id=job_uuid,
            )
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise

    @application.get(
        "/v1/ingestion/jobs/{job_id}",
        response_model=RagIngestionJobResponse,
        status_code=status.HTTP_200_OK,
    )
    async def get_ingestion_job(job_id: uuid.UUID, request: Request) -> RagIngestionJobResponse:
        cfg: Config = request.app.state.config
        active_job_store: IngestionJobStore = request.app.state.job_store
        active_replay_guard: ReplayGuard = request.app.state.replay_guard

        raw_body = await request.body()
        caller = await authenticate_ingestion_request(
            request,
            raw_body=raw_body,
            config=cfg,
            replay_guard=active_replay_guard,
        )
        if not caller.has_any_permission("kb.write", "role.manage", "ticket.read:org"):
            raise ServiceAuthError(403, "FORBIDDEN", "Permission denied to inspect ingestion jobs")

        job = await active_job_store.get_job(job_id)
        if job is None or job.org_id != caller.org_id:
            raise ServiceAuthError(404, "NOT_FOUND", "Ingestion job not found in this organization")
        return job

    @application.get(
        "/v1/ingestion/documents",
        response_model=RagDocumentListResponse,
        status_code=status.HTTP_200_OK,
    )
    async def list_documents(
        request: Request,
        access_level: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> RagDocumentListResponse:
        cfg: Config = request.app.state.config
        active_builder: RAGBuilder = request.app.state.builder
        active_job_store: IngestionJobStore = request.app.state.job_store
        active_replay_guard: ReplayGuard = request.app.state.replay_guard

        raw_body = await request.body()
        caller = await authenticate_ingestion_request(
            request,
            raw_body=raw_body,
            config=cfg,
            replay_guard=active_replay_guard,
        )
        if limit < 1 or limit > 100 or offset < 0:
            raise ServiceAuthError(422, "VALIDATION_ERROR", "Invalid pagination parameters")

        requested_tier: AccessLevel | None = None
        if access_level is not None:
            if access_level not in VALID_ACCESS_LEVELS:
                raise ServiceAuthError(
                    422, "VALIDATION_ERROR", f"Invalid access_level '{access_level}'"
                )
            requested_tier = access_level  # type: ignore[assignment]

        try:
            allowed_tiers = resolve_allowed_tiers(caller.authorized_kb_tiers, requested_tier)
        except PermissionError as exc:
            raise ServiceAuthError(403, "FORBIDDEN", str(exc)) from exc

        db_docs = await active_builder.list_documents(
            org_id=caller.org_id,
            authorized_kb_tiers=caller.authorized_kb_tiers,
            access_level=requested_tier,
            limit=limit,
            offset=offset,
        )

        if offset > 0:
            return RagDocumentListResponse(documents=db_docs)

        by_doc_id: dict[uuid.UUID, RagDocumentStatusResponse] = {
            doc.document_id: doc for doc in db_docs
        }
        pending_overlay: list[RagDocumentStatusResponse] = []
        seen_job_docs: set[uuid.UUID] = set()
        for job in await active_job_store.list_org_jobs(caller.org_id):
            if job.document_id is None or job.document_id in seen_job_docs:
                continue
            seen_job_docs.add(job.document_id)
            if job.access_level not in allowed_tiers:
                continue
            if job.status in {"queued", "processing"}:
                converted = job_to_document_status(job)
                if converted is not None:
                    if job.document_id in by_doc_id:
                        by_doc_id[job.document_id] = by_doc_id[job.document_id].model_copy(
                            update={"status": job.status}
                        )
                    else:
                        pending_overlay.append(converted)
            elif job.status == "failed" and job.document_id not in by_doc_id:
                converted = job_to_document_status(job)
                if converted is not None:
                    pending_overlay.append(converted)

        combined = [*pending_overlay, *by_doc_id.values()][:limit]
        return RagDocumentListResponse(documents=combined)

    @application.get(
        "/v1/ingestion/documents/{document_id}",
        response_model=RagDocumentStatusResponse,
        status_code=status.HTTP_200_OK,
    )
    async def get_document_status(
        document_id: uuid.UUID,
        request: Request,
    ) -> RagDocumentStatusResponse:
        cfg: Config = request.app.state.config
        active_builder: RAGBuilder = request.app.state.builder
        active_job_store: IngestionJobStore = request.app.state.job_store
        active_replay_guard: ReplayGuard = request.app.state.replay_guard

        raw_body = await request.body()
        caller = await authenticate_ingestion_request(
            request,
            raw_body=raw_body,
            config=cfg,
            replay_guard=active_replay_guard,
        )

        try:
            doc = await active_builder.get_document(
                org_id=caller.org_id,
                authorized_kb_tiers=caller.authorized_kb_tiers,
                document_id=document_id,
            )
            if await active_job_store.is_document_locked(
                org_id=caller.org_id,
                document_id=document_id,
            ):
                latest = await active_job_store.get_latest_document_job(
                    caller.org_id,
                    document_id,
                )
                if latest and latest.status in {"queued", "processing"}:
                    doc = doc.model_copy(update={"status": latest.status})
            return doc
        except PermissionError as exc:
            raise ServiceAuthError(403, "FORBIDDEN", str(exc)) from exc
        except LookupError as exc:
            latest = await active_job_store.get_latest_document_job(caller.org_id, document_id)
            if (
                latest is not None
                and latest.org_id == caller.org_id
                and latest.status in {"queued", "processing", "failed"}
            ):
                if latest.access_level and latest.access_level not in caller.authorized_kb_tiers:
                    raise ServiceAuthError(
                        403,
                        "FORBIDDEN",
                        (
                            "Permission denied: caller lacks access to "
                            f"'{latest.access_level}' KB tier"
                        ),
                    ) from exc
                converted = job_to_document_status(latest)
                if converted is not None:
                    return converted
            raise ServiceAuthError(404, "NOT_FOUND", str(exc)) from exc

    @application.delete(
        "/v1/ingestion/documents/{document_id}",
        response_model=RagDeleteDocumentResponse,
        status_code=status.HTTP_200_OK,
    )
    async def delete_document(
        document_id: uuid.UUID,
        request: Request,
    ) -> RagDeleteDocumentResponse:
        cfg: Config = request.app.state.config
        active_builder: RAGBuilder = request.app.state.builder
        active_job_store: IngestionJobStore = request.app.state.job_store
        active_replay_guard: ReplayGuard = request.app.state.replay_guard

        raw_body = await request.body()
        caller = await authenticate_ingestion_request(
            request,
            raw_body=raw_body,
            config=cfg,
            replay_guard=active_replay_guard,
        )
        if not caller.has_any_permission("kb.delete", "role.manage"):
            raise ServiceAuthError(
                403,
                "FORBIDDEN",
                "Permission denied: 'kb.delete' or 'role.manage' is required to delete documents",
            )

        if await active_job_store.is_document_locked(org_id=caller.org_id, document_id=document_id):
            raise ServiceAuthError(409, "CONFLICT", "Active ingestion job in progress")

        deleted_count = await active_builder.delete_file(
            document_id=document_id,
            org_id=caller.org_id,
        )
        if deleted_count == 0:
            raise ServiceAuthError(
                404, "NOT_FOUND", "Knowledge base document not found in this organization"
            )

        return RagDeleteDocumentResponse(
            status="deleted",
            document_id=document_id,
            chunks_deleted=deleted_count,
        )

    # -----------------------------------------------------------------------
    # Retrieval Endpoint (Backend Proxy + Orchestrator HttpKnowledgeRetriever)
    # -----------------------------------------------------------------------

    @application.post(
        "/v1/kb/retrieve",
        response_model=RetrieveResponse,
        status_code=status.HTTP_200_OK,
    )
    async def retrieve_kb(request: Request) -> RetrieveResponse:
        cfg: Config = request.app.state.config
        active_builder: RAGBuilder = request.app.state.builder
        active_replay_guard: ReplayGuard = request.app.state.replay_guard

        raw_body = await _read_raw_body_bounded(request, max_bytes=1024 * 1024)
        caller = await authenticate_retrieve_request(
            request,
            raw_body=raw_body,
            config=cfg,
            replay_guard=active_replay_guard,
        )

        try:
            body_json = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ServiceAuthError(422, "VALIDATION_ERROR", "Malformed JSON request body") from exc

        try:
            payload = RetrieveRequest.model_validate(body_json)
        except ValidationError as exc:
            return _error_response(
                422,
                "VALIDATION_ERROR",
                "Request validation failed",
                details=jsonable_encoder(exc.errors()),
            )

        try:
            resolve_allowed_tiers(caller.authorized_kb_tiers, payload.access_level)
        except PermissionError as exc:
            raise ServiceAuthError(403, "FORBIDDEN", str(exc)) from exc

        results = await active_builder.search(
            query=payload.query,
            org_id=caller.org_id,
            authorized_kb_tiers=caller.authorized_kb_tiers,
            limit=payload.limit,
            access_level=payload.access_level,
            min_similarity=payload.min_similarity,
            sibling_window=payload.sibling_window,
            use_rerank=payload.use_rerank,
        )

        items: list[RetrieveResultItem] = []
        allowed_set = set(caller.authorized_kb_tiers)
        for res in results:
            meta = res.metadata or {}
            tier = str(meta.get("access_level") or "")
            if tier not in VALID_ACCESS_LEVELS or tier not in allowed_set:
                continue
            doc_uuid = uuid.UUID(str(meta["document_id"]))
            chunk_idx = int(meta.get("chunk_index", 0))
            item_id = (
                uuid.UUID(str(meta["id"]))
                if meta.get("id")
                else uuid.uuid5(doc_uuid, f"chunk-{chunk_idx}")
            )
            items.append(
                RetrieveResultItem(
                    id=item_id,
                    document_id=doc_uuid,
                    chunk_index=chunk_idx,
                    title=str(meta.get("title") or "KB Document")[:255],
                    content=res.content,
                    access_level=tier,  # type: ignore[arg-type]
                    similarity_score=(
                        float(res.score) if res.score is not None else None
                    ),
                    is_sibling=bool(meta.get("is_sibling", False)),
                )
            )

        return RetrieveResponse(results=items)

    return application


app = create_app()
