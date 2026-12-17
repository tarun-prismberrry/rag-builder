"""Processor registry mapping file extensions to local processors."""

from __future__ import annotations

from pathlib import Path

from rag_builder.config import Config
from rag_builder.models import ParsedDocument
from rag_builder.processors.base import DocumentProcessor


class ProcessorRegistry:
    """Registry for document processors keyed by lowercase dot-extension."""

    def __init__(self) -> None:
        self._processors: dict[str, DocumentProcessor] = {}

    def register(self, processor: DocumentProcessor) -> None:
        for ext in processor.extensions:
            self._processors[ext.lower()] = processor

    def get(self, extension: str) -> DocumentProcessor | None:
        return self._processors.get(extension.lower())

    def supported_extensions(self) -> set[str]:
        return set(self._processors.keys())

    def process(self, file_path: Path, config: Config) -> ParsedDocument:
        ext = file_path.suffix.lower()
        processor = self._processors.get(ext)
        if not processor:
            supported = ", ".join(sorted(self._processors.keys()))
            raise ValueError(f"No processor for '{ext}'. Supported: {supported}")
        return processor.process(file_path, config)
