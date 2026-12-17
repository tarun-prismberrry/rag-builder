# RAG Builder (`cp-rag_service`)

Multi-tenant RAG Builder SDK and Option A FastAPI microservice (`CONTRACTS.md` v4.1) designed for `support_ai-backend`, `support-agent-orchestrator`, `agentic-frontend`, and `mcp-server`.

## Architecture

- **PostgreSQL `pgvector` via `app_user` RLS (`CONTRACTS.md` §6):** Connects directly to `support_ai_db` (`public.knowledge_base_articles`, `VECTOR(384)`) as non-superuser `app_user` (`NO BYPASSRLS`), executing `SELECT set_config('app.current_org_id', :org_id, true)` on every transaction.
- **100% Free Local Models (Zero OpenAI Dependency):**
  - **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, L2 unit-normalized).
  - **Reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (in-process cross-encoder reranking with graceful fallback).
  - **Document Parsing:** Pure local extraction for `.pdf` (`pymupdf4llm` / `pymupdf`), `.docx` (`python-docx`), `.html`/`.htm` (`beautifulsoup4`), `.csv`/`.xlsx`/`.xls` (`pandas`, `openpyxl`), and `.txt`/`.md`.
- **Option A HTTP Endpoints (Port `8002`):**
  - `POST /v1/ingestion/documents` — HMAC-SHA256 authenticated multipart upload (`202 Accepted` async job).
  - `GET /v1/ingestion/jobs/{job_id}` — Poll job status (`queued | processing | completed | failed`).
  - `GET /v1/ingestion/documents` & `GET /v1/ingestion/documents/{document_id}` — Tenant & tier-filtered document status.
  - `DELETE /v1/ingestion/documents/{document_id}` — Tenant-isolated deletion (`409 Conflict` if active ingestion job is running).
  - `POST /v1/kb/retrieve` — Accepts both Backend HMAC-SHA256 (`INTERNAL_SERVICE_KEY`) and Orchestrator Bearer (`RAG_SERVICE_TOKEN`), enforces `X-Org-ID` + `X-Authorized-Tiers`, supports `min_similarity`, `sibling_window` (`0..3`), and cross-encoder reranking.
  - `GET /health/live` & `GET /health/ready`.

## Quickstart

```bash
cp .env.example .env
uv sync
uv run rag-builder
```

## Wiring Existing Services (When Ready)

1. In `support_ai-backend/.env`:
   - `RAG_SERVICE_URL=http://127.0.0.1:8002` (or `http://rag-service:8002` in Docker)
   - `RAG_SERVICE_TOKEN=<same as RAG_SERVICE_TOKEN in rag-builder/.env>`
   - Ensure `INTERNAL_SERVICE_KEY` matches `rag-builder/.env`.
2. In `support-agent-orchestrator/.env`:
   - `RAG_BASE_URL=http://127.0.0.1:8002`
   - `RAG_SERVICE_TOKEN=<same as RAG_SERVICE_TOKEN in rag-builder/.env>`

## Verification

```bash
uv run pytest -v
uv run ruff check src tests
```
