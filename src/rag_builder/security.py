"""Fail-closed service authentication (HMAC-SHA256 + Bearer) and RBAC context helpers."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
import uuid
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from fastapi import Request

from rag_builder.config import Config
from rag_builder.models import VALID_ACCESS_LEVELS, AccessLevel


class ServiceAuthError(Exception):
    """Raised when internal service auth or trusted caller headers fail validation."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CallerContext:
    """Zero-JWT trusted tenant, actor, tier, and permission context from headers."""

    org_id: uuid.UUID
    actor_id: uuid.UUID | None
    authorized_kb_tiers: tuple[AccessLevel, ...]
    permissions: tuple[str, ...]
    service_id: str | None = None

    def has_permission(self, permission: str) -> bool:
        return "*" in self.permissions or permission in self.permissions

    def has_any_permission(self, *permissions: str) -> bool:
        if "*" in self.permissions:
            return True
        return any(perm in self.permissions for perm in permissions)


def compute_body_sha256(body: bytes) -> str:
    """Return lowercase hex SHA-256 digest of raw HTTP request bytes."""
    return hashlib.sha256(body).hexdigest()


def build_internal_signature(
    *,
    service_id: str,
    timestamp: int,
    method: str,
    path: str,
    body: bytes,
    secret: str,
    request_id: str | None = None,
) -> str:
    """Compute CONTRACTS.md v4.1 HMAC-SHA256 canonical signature."""
    body_hash = compute_body_sha256(body)
    if request_id is not None:
        canonical = f"{service_id}:{timestamp}:{request_id}:{method.upper()}:{path}:{body_hash}"
    else:
        canonical = f"{service_id}:{timestamp}:{method.upper()}:{path}:{body_hash}"
    return hmac.new(
        secret.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


@runtime_checkable
class ReplayGuard(Protocol):
    """Single-use nonce/signature replay prevention boundary."""

    async def claim(self, key: str, ttl_seconds: int) -> bool: ...


class InMemoryReplayGuard:
    """Bounded TTL in-memory replay guard for standalone/testing mode."""

    def __init__(self, max_entries: int = 10_000) -> None:
        self._entries: dict[str, float] = {}
        self._max_entries = max_entries
        self._lock = asyncio.Lock()

    async def claim(self, key: str, ttl_seconds: int) -> bool:
        now = time.monotonic()
        async with self._lock:
            expired = [k for k, exp in self._entries.items() if exp <= now]
            for k in expired:
                del self._entries[k]
            if key in self._entries:
                return False
            if len(self._entries) >= self._max_entries:
                oldest_key = min(self._entries, key=self._entries.__getitem__)
                del self._entries[oldest_key]
            self._entries[key] = now + max(1, ttl_seconds)
            return True


class RedisReplayGuard:
    """Distributed Redis SET NX EX replay guard."""

    def __init__(self, redis_client) -> None:
        self._redis = redis_client

    async def claim(self, key: str, ttl_seconds: int) -> bool:
        try:
            claimed = await self._redis.set(key, "1", nx=True, ex=max(1, ttl_seconds))
            return bool(claimed)
        except Exception as exc:
            raise ServiceAuthError(
                503,
                "SERVICE_UNAVAILABLE",
                "Internal replay protection unavailable",
            ) from exc


def parse_caller_context(
    request: Request,
    *,
    service_id: str | None = None,
    require_tiers_header: bool = True,
) -> CallerContext:
    """Parse and validate zero-JWT X-Org-ID, X-Actor-ID, X-Authorized-Tiers, X-Permissions."""
    raw_org = (request.headers.get("X-Org-ID") or "").strip()
    if not raw_org:
        raise ServiceAuthError(401, "UNAUTHORIZED", "Missing X-Org-ID header")
    try:
        org_uuid = uuid.UUID(raw_org)
    except ValueError as exc:
        raise ServiceAuthError(422, "VALIDATION_ERROR", "Malformed X-Org-ID header") from exc

    raw_actor = (request.headers.get("X-Actor-ID") or "").strip()
    actor_uuid: uuid.UUID | None = None
    if raw_actor:
        try:
            actor_uuid = uuid.UUID(raw_actor)
        except ValueError as exc:
            raise ServiceAuthError(422, "VALIDATION_ERROR", "Malformed X-Actor-ID header") from exc

    raw_tiers = request.headers.get("X-Authorized-Tiers")
    if raw_tiers is None and require_tiers_header:
        raise ServiceAuthError(403, "FORBIDDEN", "Missing X-Authorized-Tiers header")
    tiers: list[AccessLevel] = []
    if raw_tiers:
        for item in raw_tiers.split(","):
            cleaned = item.strip()
            if cleaned in VALID_ACCESS_LEVELS and cleaned not in tiers:
                tiers.append(cleaned)  # type: ignore[arg-type]

    raw_perms = request.headers.get("X-Permissions") or ""
    permissions = tuple(
        dict.fromkeys(item.strip() for item in raw_perms.split(",") if item.strip())
    )

    return CallerContext(
        org_id=org_uuid,
        actor_id=actor_uuid,
        authorized_kb_tiers=tuple(tiers),
        permissions=permissions,
        service_id=service_id,
    )


async def verify_hmac_request(
    request: Request,
    *,
    raw_body: bytes,
    config: Config,
    replay_guard: ReplayGuard,
    require_request_id: bool = True,
) -> str:
    """Verify timestamped HMAC-SHA256 request headers and replay protection."""
    service_id = (request.headers.get("X-Service-Id") or "").strip()
    raw_ts = (request.headers.get("X-Timestamp") or "").strip()
    raw_req_id = request.headers.get("X-Request-ID")
    signature = (request.headers.get("X-Service-Signature") or "").strip().lower()

    if not service_id or not raw_ts or not signature:
        raise ServiceAuthError(401, "UNAUTHORIZED", "Missing internal HMAC authentication headers")

    if service_id not in config.allowed_services_set:
        raise ServiceAuthError(401, "UNAUTHORIZED", "Unknown internal service identity")

    try:
        req_ts = int(raw_ts)
    except ValueError as exc:
        raise ServiceAuthError(401, "UNAUTHORIZED", "Malformed X-Timestamp header") from exc

    normalized_req_id: str | None = None
    if raw_req_id is not None:
        cleaned_req_id = raw_req_id.strip()
        try:
            uuid.UUID(cleaned_req_id)
        except ValueError as exc:
            raise ServiceAuthError(401, "UNAUTHORIZED", "Malformed X-Request-ID header") from exc
        normalized_req_id = cleaned_req_id
    elif require_request_id:
        raise ServiceAuthError(401, "UNAUTHORIZED", "Missing X-Request-ID header")

    now_ts = int(time.time())
    if abs(now_ts - req_ts) > config.internal_signature_max_skew_seconds:
        raise ServiceAuthError(
            401,
            "UNAUTHORIZED",
            "Internal request signature expired or clock skew exceeded",
        )

    expected_sig = build_internal_signature(
        service_id=service_id,
        timestamp=req_ts,
        method=request.method,
        path=request.url.path,
        body=raw_body,
        secret=config.internal_service_key,
        request_id=normalized_req_id,
    )
    if not hmac.compare_digest(signature, expected_sig):
        raise ServiceAuthError(401, "UNAUTHORIZED", "Invalid internal service signature")

    replay_ttl = config.internal_signature_max_skew_seconds * 2
    if normalized_req_id is not None:
        if not await replay_guard.claim(
            f"internal:rag:req:{service_id}:{normalized_req_id}",
            replay_ttl,
        ):
            raise ServiceAuthError(401, "UNAUTHORIZED", "Replayed internal request ID rejected")

    if not await replay_guard.claim(f"internal:rag:sig:{service_id}:{signature}", replay_ttl):
        raise ServiceAuthError(401, "UNAUTHORIZED", "Replayed internal request signature rejected")

    return service_id


def verify_bearer_token(request: Request, *, config: Config) -> None:
    """Verify Authorization: Bearer <RAG_SERVICE_TOKEN> using constant-time comparison."""
    expected = (config.rag_service_token or "").strip()
    if not expected:
        raise ServiceAuthError(401, "UNAUTHORIZED", "RAG service token is not configured")

    auth_header = (request.headers.get("Authorization") or "").strip()
    if not auth_header or not auth_header.lower().startswith("bearer "):
        raise ServiceAuthError(401, "UNAUTHORIZED", "Missing Bearer service token")

    supplied = auth_header[7:].strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise ServiceAuthError(401, "UNAUTHORIZED", "Invalid RAG service token")


async def authenticate_ingestion_request(
    request: Request,
    *,
    raw_body: bytes,
    config: Config,
    replay_guard: ReplayGuard,
) -> CallerContext:
    """Authenticate Backend -> RAG ingestion/document calls using 6-part HMAC + caller context."""
    service_id = await verify_hmac_request(
        request,
        raw_body=raw_body,
        config=config,
        replay_guard=replay_guard,
        require_request_id=True,
    )
    return parse_caller_context(request, service_id=service_id, require_tiers_header=True)


async def authenticate_retrieve_request(
    request: Request,
    *,
    raw_body: bytes,
    config: Config,
    replay_guard: ReplayGuard,
) -> CallerContext:
    """Authenticate /v1/kb/retrieve calls from Backend (HMAC) or Orchestrator (Bearer)."""
    has_hmac_headers = any(
        request.headers.get(name)
        for name in ("X-Service-Id", "X-Timestamp", "X-Service-Signature")
    )
    has_bearer = bool((request.headers.get("Authorization") or "").strip())

    service_id: str | None = None
    if has_hmac_headers:
        service_id = await verify_hmac_request(
            request,
            raw_body=raw_body,
            config=config,
            replay_guard=replay_guard,
            require_request_id=True,
        )
        if has_bearer and (config.rag_service_token or "").strip():
            verify_bearer_token(request, config=config)
    elif has_bearer:
        verify_bearer_token(request, config=config)
        service_id = "bearer-service"
    else:
        raise ServiceAuthError(
            401,
            "UNAUTHORIZED",
            "Missing internal HMAC or Bearer service credentials",
        )

    return parse_caller_context(request, service_id=service_id, require_tiers_header=True)
