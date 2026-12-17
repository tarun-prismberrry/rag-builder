"""Local PDF processor using PyMuPDF and PyMuPDF4LLM (zero external API calls)."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
import pymupdf4llm

from rag_builder.chunker import estimate_tokens, parsed_document_from_markdown
from rag_builder.config import Config
from rag_builder.models import ParsedDocument

OMITTED_IMAGE_RE = re.compile(
    r"\*\*==>\s*picture\s*\[[^\]]+\]\s*intentionally omitted\s*<==\*\*",
    re.IGNORECASE,
)
PYMUPDF_PAGE_END_RE = re.compile(
    r"^\s*---\s*end of page(?:\.page_number)?=\d+\s*---\s*$",
    re.MULTILINE,
)
PAGE_MARKER_STRIP_RE = re.compile(
    r"(?:<!--\s*pagebreak\s*-->)|(?:^\s*---\s*Page\s+\d+\s*---\s*$)",
    re.MULTILINE,
)
HTML_BREAK_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
NUMBERED_BREAK_RUN_RE = re.compile(r"\|\s*\d+(?:\s*<br\s*/?>\s*\d+){3,}", re.IGNORECASE)
GLUED_WORD_RE = re.compile(r"\b[A-Za-z]{2,}[a-z][A-Z][A-Za-z]*\b")

HTML_BREAK_PENALTY = 8
GLUED_WORD_PENALTY = 20
MANGLED_TABLE_PENALTY = 120
TINY_BLOCK_MIN_COUNT = 20
TINY_BLOCK_RATIO_THRESHOLD = 0.2
TINY_BLOCK_PENALTY_SCALE = 200


class PDFProcessor:
    """Process PDF files locally using PyMuPDF4LLM layout extraction with plain-text fallback."""

    extensions = {".pdf"}

    def process(self, file_path: Path, config: Config) -> ParsedDocument:
        markdown, extraction_method = self._extract_markdown(file_path)
        markdown = OMITTED_IMAGE_RE.sub("", markdown).strip()
        if not self._has_meaningful_text(markdown):
            raise ValueError(f"No extractable text found in PDF '{file_path.name}'")

        document = parsed_document_from_markdown(
            markdown,
            title=file_path.stem,
            source_type="pdf",
        )
        document.metadata["pdf_extraction_method"] = extraction_method
        return document

    def _has_meaningful_text(self, markdown: str) -> bool:
        cleaned = OMITTED_IMAGE_RE.sub("", markdown)
        cleaned = PAGE_MARKER_STRIP_RE.sub("", cleaned)
        return bool(cleaned.strip())

    def _extract_markdown(self, file_path: Path) -> tuple[str, str]:
        layout_markdown = ""
        try:
            layout_markdown = pymupdf4llm.to_markdown(str(file_path), page_separators=True)
            layout_markdown = PYMUPDF_PAGE_END_RE.sub("<!-- pagebreak -->", layout_markdown)
        except Exception:
            layout_markdown = ""

        if self._has_meaningful_text(layout_markdown) and self._is_usable_markdown(layout_markdown):
            return layout_markdown, "pymupdf4llm-layout"

        plain_text_markdown = self._extract_plain_text_markdown(file_path)
        if self._has_meaningful_text(plain_text_markdown) and self._is_usable_markdown(
            plain_text_markdown
        ):
            return plain_text_markdown, "pymupdf-plain-text"

        candidates = [
            (layout_markdown, "pymupdf4llm-layout"),
            (plain_text_markdown, "pymupdf-plain-text"),
        ]
        non_empty = [c for c in candidates if self._has_meaningful_text(c[0])]
        if not non_empty:
            return "", "none"

        return min(
            non_empty,
            key=lambda candidate: self._markdown_quality_penalty(candidate[0]),
        )

    def _extract_plain_text_markdown(self, file_path: Path) -> str:
        pages: list[str] = []
        with pymupdf.open(file_path) as doc:
            for page_number, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append(f"--- Page {page_number} ---\n\n{text}")
        return "\n\n".join(pages)

    def _is_usable_markdown(self, markdown: str) -> bool:
        return self._markdown_quality_penalty(markdown) < 100

    def _markdown_quality_penalty(self, markdown: str) -> float:
        text = markdown.strip()
        if not text:
            return float("inf")

        blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
        block_count = max(1, len(blocks))
        tiny_block_ratio = sum(1 for block in blocks if estimate_tokens(block) <= 2) / block_count
        tiny_block_penalty = (
            max(0.0, tiny_block_ratio - TINY_BLOCK_RATIO_THRESHOLD) * TINY_BLOCK_PENALTY_SCALE
            if block_count > TINY_BLOCK_MIN_COUNT
            else 0.0
        )

        return (
            HTML_BREAK_RE.subn("", text)[1] * HTML_BREAK_PENALTY
            + NUMBERED_BREAK_RUN_RE.subn("", text)[1] * MANGLED_TABLE_PENALTY
            + GLUED_WORD_RE.subn("", text)[1] * GLUED_WORD_PENALTY
            + tiny_block_penalty
        )
