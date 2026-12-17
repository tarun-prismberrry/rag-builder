"""Plain-text and Markdown processor."""

from __future__ import annotations

from pathlib import Path

from rag_builder.chunker import parsed_document_from_markdown
from rag_builder.config import Config
from rag_builder.models import ParsedDocument


class TextProcessor:
    """Process plain-text and Markdown files into ordered blocks."""

    extensions = {".txt", ".md", ".markdown"}

    def process(self, file_path: Path, config: Config) -> ParsedDocument:
        text = file_path.read_text(encoding="utf-8-sig", errors="replace")
        source_type = "markdown" if file_path.suffix.lower() in {".md", ".markdown"} else "text"
        return parsed_document_from_markdown(
            text,
            title=file_path.stem,
            source_type=source_type,
        )
