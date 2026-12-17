"""Base interface for document processors."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from rag_builder.config import Config
from rag_builder.models import ParsedDocument


@runtime_checkable
class DocumentProcessor(Protocol):
    """Standard interface for local document processors."""

    extensions: set[str]

    def process(self, file_path: Path, config: Config) -> ParsedDocument:
        """Parse a file on disk into an ordered ParsedDocument."""
        ...
