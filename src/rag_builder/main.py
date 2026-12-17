"""CLI entrypoint for running the RAG Builder Option A HTTP service."""

from __future__ import annotations

import logging

import uvicorn

from rag_builder.config import get_settings


def main() -> None:
    """Start uvicorn serving rag_builder.app:app."""
    settings = get_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
    uvicorn.run(
        "rag_builder.app:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
