"""Asynchronous ingestion job tracking and per-document conflict locking."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

from rag_builder.models import AccessLevel, RagDocumentStatusResponse, RagIngestionJobResponse


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@runtime_checkable
class IngestionJobStore(Protocol):
    """Persistence boundary for Option A ingestion job status & active document locks."""

    async def try_acquire_document_lock(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
        ttl_seconds: int = 1800,
    ) -> bool: ...

    async def release_document_lock(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> None: ...

    async def is_document_locked(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> bool: ...

    async def create_job(self, job: RagIngestionJobResponse, *, ttl_seconds: int) -> None: ...

    async def update_job(
        self,
        job_id: uuid.UUID,
        *,
        status: str | None = None,
        title: str | None = None,
        chunks_created: int | None = None,
        error_message: str | None = None,
        ttl_seconds: int = 3600,
    ) -> RagIngestionJobResponse | None: ...

    async def get_job(self, job_id: uuid.UUID) -> RagIngestionJobResponse | None: ...

    async def list_org_jobs(
        self,
        org_id: uuid.UUID,
    ) -> list[RagIngestionJobResponse]: ...

    async def get_latest_document_job(
        self,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> RagIngestionJobResponse | None: ...


class InMemoryIngestionJobStore:
    """Thread/async-safe in-memory job store for single-process or offline testing."""

    def __init__(self) -> None:
        self._jobs: dict[uuid.UUID, RagIngestionJobResponse] = {}
        self._org_index: dict[uuid.UUID, list[uuid.UUID]] = {}
        self._doc_locks: dict[tuple[uuid.UUID, uuid.UUID], uuid.UUID] = {}
        self._lock = asyncio.Lock()

    async def try_acquire_document_lock(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
        ttl_seconds: int = 1800,
    ) -> bool:
        async with self._lock:
            key = (org_id, document_id)
            if key in self._doc_locks:
                return False
            self._doc_locks[key] = job_id
            return True

    async def release_document_lock(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> None:
        async with self._lock:
            key = (org_id, document_id)
            if self._doc_locks.get(key) == job_id:
                del self._doc_locks[key]

    async def is_document_locked(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> bool:
        async with self._lock:
            return (org_id, document_id) in self._doc_locks

    async def create_job(self, job: RagIngestionJobResponse, *, ttl_seconds: int) -> None:
        async with self._lock:
            self._jobs[job.job_id] = job
            ids = self._org_index.setdefault(job.org_id, [])
            if job.job_id not in ids:
                ids.insert(0, job.job_id)

    async def update_job(
        self,
        job_id: uuid.UUID,
        *,
        status: str | None = None,
        title: str | None = None,
        chunks_created: int | None = None,
        error_message: str | None = None,
        ttl_seconds: int = 3600,
    ) -> RagIngestionJobResponse | None:
        async with self._lock:
            current = self._jobs.get(job_id)
            if current is None:
                return None
            updated = current.model_copy(
                update={
                    **({"status": status} if status is not None else {}),
                    **({"title": title} if title is not None else {}),
                    **({"chunks_created": chunks_created} if chunks_created is not None else {}),
                    **({"error_message": error_message} if error_message is not None else {}),
                    "updated_at": _utcnow(),
                }
            )
            self._jobs[job_id] = updated
            return updated

    async def get_job(self, job_id: uuid.UUID) -> RagIngestionJobResponse | None:
        async with self._lock:
            return self._jobs.get(job_id)

    async def list_org_jobs(self, org_id: uuid.UUID) -> list[RagIngestionJobResponse]:
        async with self._lock:
            job_ids = list(self._org_index.get(org_id, []))
            return [self._jobs[jid] for jid in job_ids if jid in self._jobs]

    async def get_latest_document_job(
        self,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> RagIngestionJobResponse | None:
        jobs = await self.list_org_jobs(org_id)
        for job in jobs:
            if job.document_id == document_id:
                return job
        return None


class RedisIngestionJobStore:
    """Redis-backed ingestion job state & distributed per-document lock."""

    _RELEASE_LOCK_LUA = """
    if redis.call("get", KEYS[1]) == ARGV[1] then
        return redis.call("del", KEYS[1])
    else
        return 0
    end
    """

    def __init__(self, redis_client) -> None:
        self._redis = redis_client

    @staticmethod
    def _job_key(job_id: uuid.UUID) -> str:
        return f"rag:job:{job_id}"

    @staticmethod
    def _org_jobs_key(org_id: uuid.UUID) -> str:
        return f"rag:org_jobs:{org_id}"

    @staticmethod
    def _doc_lock_key(org_id: uuid.UUID, document_id: uuid.UUID) -> str:
        return f"rag:doc_lock:{org_id}:{document_id}"

    async def try_acquire_document_lock(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
        ttl_seconds: int = 1800,
    ) -> bool:
        claimed = await self._redis.set(
            self._doc_lock_key(org_id, document_id),
            str(job_id),
            nx=True,
            ex=max(30, ttl_seconds),
        )
        return bool(claimed)

    async def release_document_lock(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> None:
        await self._redis.eval(
            self._RELEASE_LOCK_LUA,
            1,
            self._doc_lock_key(org_id, document_id),
            str(job_id),
        )

    async def is_document_locked(
        self,
        *,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> bool:
        exists = await self._redis.exists(self._doc_lock_key(org_id, document_id))
        return bool(exists)

    async def create_job(self, job: RagIngestionJobResponse, *, ttl_seconds: int) -> None:
        payload = job.model_dump_json()
        pipe = self._redis.pipeline(transaction=True)
        pipe.set(self._job_key(job.job_id), payload, ex=max(60, ttl_seconds))
        pipe.lpush(self._org_jobs_key(job.org_id), str(job.job_id))
        pipe.ltrim(self._org_jobs_key(job.org_id), 0, 199)
        pipe.expire(self._org_jobs_key(job.org_id), max(60, ttl_seconds))
        await pipe.execute()

    async def update_job(
        self,
        job_id: uuid.UUID,
        *,
        status: str | None = None,
        title: str | None = None,
        chunks_created: int | None = None,
        error_message: str | None = None,
        ttl_seconds: int = 3600,
    ) -> RagIngestionJobResponse | None:
        current = await self.get_job(job_id)
        if current is None:
            return None
        updated = current.model_copy(
            update={
                **({"status": status} if status is not None else {}),
                **({"title": title} if title is not None else {}),
                **({"chunks_created": chunks_created} if chunks_created is not None else {}),
                **({"error_message": error_message} if error_message is not None else {}),
                "updated_at": _utcnow(),
            }
        )
        await self._redis.set(
            self._job_key(job_id),
            updated.model_dump_json(),
            ex=max(60, ttl_seconds),
        )
        return updated

    async def get_job(self, job_id: uuid.UUID) -> RagIngestionJobResponse | None:
        raw = await self._redis.get(self._job_key(job_id))
        if not raw:
            return None
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return RagIngestionJobResponse.model_validate(json.loads(text))

    async def list_org_jobs(self, org_id: uuid.UUID) -> list[RagIngestionJobResponse]:
        raw_ids = await self._redis.lrange(self._org_jobs_key(org_id), 0, 99)
        if not raw_ids:
            return []
        keys = [
            self._job_key(uuid.UUID(item.decode("utf-8") if isinstance(item, bytes) else item))
            for item in raw_ids
        ]
        raw_jobs = await self._redis.mget(keys)
        jobs: list[RagIngestionJobResponse] = []
        for raw in raw_jobs:
            if not raw:
                continue
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            jobs.append(RagIngestionJobResponse.model_validate(json.loads(text)))
        return jobs

    async def get_latest_document_job(
        self,
        org_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> RagIngestionJobResponse | None:
        jobs = await self.list_org_jobs(org_id)
        for job in jobs:
            if job.document_id == document_id:
                return job
        return None


def job_to_document_status(job: RagIngestionJobResponse) -> RagDocumentStatusResponse | None:
    """Convert an active/failed job into a RagDocumentStatusResponse when DB has no rows yet."""
    if job.document_id is None:
        return None
    tier: AccessLevel = job.access_level or "public"
    return RagDocumentStatusResponse(
        document_id=job.document_id,
        org_id=job.org_id,
        title=job.title or "Uploading document",
        access_level=tier,
        status=job.status,
        chunk_count=int(job.chunks_created or 0),
        created_at=job.created_at,
        updated_at=job.updated_at,
    )
