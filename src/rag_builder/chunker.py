"""Structure-aware chunking helpers producing sequential pgvector-ready chunks."""

from __future__ import annotations

import hashlib
import re
import uuid

from rag_builder.models import AccessLevel, Chunk, ParsedBlock, ParsedDocument

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
PAGE_BREAK_RE = re.compile(
    r"(?:\f)|(?:<!--\s*pagebreak\s*-->)|(?:^\s*---\s*Page\s+(\d+)\s*---\s*$)",
    re.MULTILINE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count without requiring a model tokenizer."""
    return len(TOKEN_RE.findall(text))


def deterministic_chunk_id(
    org_id: str | uuid.UUID,
    document_id: str | uuid.UUID,
    chunk_index: int,
    content: str,
) -> str:
    """Generate a deterministic UUIDv5 for idempotent chunk storage."""
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    seed = f"{org_id}:{document_id}:{chunk_index}:{content_hash}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def chunk_markdown(
    content: str,
    document_id: str,
    max_tokens: int = 220,
    overlap_tokens: int = 30,
    title: str | None = None,
    source_type: str = "markdown",
    access_level: AccessLevel = "public",
) -> list[Chunk]:
    """Parse markdown text and emit sequential chunks."""
    document = parsed_document_from_markdown(
        content,
        title=title,
        source_type=source_type,
    )
    return chunk_document(
        document=document,
        document_id=document_id,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        access_level=access_level,
    )


def parsed_document_from_markdown(
    content: str,
    title: str | None = None,
    source_type: str = "markdown",
) -> ParsedDocument:
    """Convert markdown/plain text into an ordered ParsedDocument."""
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return ParsedDocument(title=(title or "")[:255], source_type=source_type, blocks=[])

    pages = _split_pages(normalized)
    blocks: list[ParsedBlock] = []
    heading_path: list[str] = []
    inferred_title = title or ""

    for page_number, page_content in pages:
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", page_content)
            if paragraph.strip()
        ]
        for paragraph in paragraphs:
            heading_match = re.match(r"^(#{1,6})\s+(.*)$", paragraph)
            block_type = "paragraph"
            block_heading_path = list(heading_path)
            if heading_match:
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                heading_path = heading_path[: max(level - 1, 0)]
                heading_path.append(heading_text)
                block_heading_path = list(heading_path)
                block_type = "heading"
                if level == 1 and (not title or inferred_title == title):
                    inferred_title = heading_text
            elif not inferred_title:
                inferred_title = _infer_title_from_text(paragraph)

            blocks.append(
                ParsedBlock(
                    text=paragraph,
                    block_type=block_type,
                    heading_path=block_heading_path,
                    page_number=page_number,
                )
            )

    final_title = (inferred_title or title or "Untitled Document").strip()[:255]
    return ParsedDocument(
        title=final_title,
        source_type=source_type,
        blocks=blocks,
    )


def _coalesce_blocks(blocks: list[ParsedBlock], max_tokens: int) -> list[ParsedBlock]:
    """Attach heading blocks to their following body block and merge small sibling paragraphs."""
    if not blocks:
        return []

    coalesced: list[ParsedBlock] = []
    pending_heading: ParsedBlock | None = None

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue

        if block.block_type == "heading" and estimate_tokens(text) <= max(16, max_tokens // 2):
            if pending_heading is not None:
                coalesced.append(pending_heading)
            pending_heading = ParsedBlock(
                text=text,
                block_type="heading",
                heading_path=list(block.heading_path),
                page_number=block.page_number,
                sheet_name=block.sheet_name,
                row_index=block.row_index,
                metadata=dict(block.metadata),
            )
            continue

        if pending_heading is not None:
            merged_text = f"{pending_heading.text}\n{text}"
            current = ParsedBlock(
                text=merged_text,
                block_type=block.block_type,
                heading_path=list(block.heading_path or pending_heading.heading_path),
                page_number=block.page_number or pending_heading.page_number,
                sheet_name=block.sheet_name or pending_heading.sheet_name,
                row_index=block.row_index,
                metadata={**pending_heading.metadata, **block.metadata},
            )
            pending_heading = None
        else:
            current = ParsedBlock(
                text=text,
                block_type=block.block_type,
                heading_path=list(block.heading_path),
                page_number=block.page_number,
                sheet_name=block.sheet_name,
                row_index=block.row_index,
                metadata=dict(block.metadata),
            )

        if (
            coalesced
            and current.block_type in {"paragraph", "list_item"}
            and coalesced[-1].block_type in {"paragraph", "list_item"}
            and coalesced[-1].heading_path == current.heading_path
            and coalesced[-1].page_number == current.page_number
            and estimate_tokens(coalesced[-1].text) + estimate_tokens(current.text) <= max_tokens
        ):
            coalesced[-1] = ParsedBlock(
                text=f"{coalesced[-1].text}\n\n{current.text}",
                block_type=coalesced[-1].block_type,
                heading_path=list(coalesced[-1].heading_path),
                page_number=coalesced[-1].page_number,
                sheet_name=coalesced[-1].sheet_name,
                row_index=coalesced[-1].row_index,
                metadata={**coalesced[-1].metadata, **current.metadata},
            )
        else:
            coalesced.append(current)

    if pending_heading is not None:
        coalesced.append(pending_heading)

    return coalesced


def chunk_document(
    document: ParsedDocument,
    document_id: str,
    max_tokens: int = 220,
    overlap_tokens: int = 30,
    access_level: AccessLevel = "public",
    title_override: str | None = None,
) -> list[Chunk]:
    """Convert a ParsedDocument into sequential searchable Chunks."""
    if not document.blocks:
        return []

    resolved_title = (title_override or document.title or "Untitled Document").strip()[:255]
    if len(resolved_title) < 2:
        resolved_title = "KB Document"

    blocks = _coalesce_blocks(document.blocks, max_tokens=max_tokens)
    chunks: list[Chunk] = []
    chunk_index = 0

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue

        segments = _split_block_text(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        for seg_idx, segment in enumerate(segments, start=1):
            raw_text = segment.strip()
            if not raw_text:
                continue

            embedding_text = _format_embedding_text(resolved_title, block, raw_text)
            metadata = {
                **document.metadata,
                **block.metadata,
                "source_type": document.source_type,
                "document_title": resolved_title,
                "heading_path": list(block.heading_path),
                "block_type": block.block_type,
                "page_number": block.page_number,
                "sheet_name": block.sheet_name,
                "row_index": block.row_index,
                "chunk_index": chunk_index,
                "token_count": estimate_tokens(raw_text),
                "segment_index": seg_idx,
                "segment_count": len(segments),
                "embedding_text": embedding_text,
            }
            chunks.append(
                Chunk(
                    content=raw_text,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    title=resolved_title,
                    access_level=access_level,
                    metadata=metadata,
                )
            )
            chunk_index += 1

    total = len(chunks)
    for chunk in chunks:
        chunk.metadata["total_chunks"] = total
    return chunks


def _format_embedding_text(title: str, block: ParsedBlock, raw_text: str) -> str:
    """Include lightweight document/section context in the vector input."""
    prefix_parts = []
    if title:
        prefix_parts.append(f"Title: {title}")
    if block.heading_path:
        prefix_parts.append(f"Section: {' > '.join(block.heading_path)}")
    if not prefix_parts:
        return raw_text
    return "\n".join(prefix_parts) + "\n\n" + raw_text


def _split_block_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    if estimate_tokens(text) <= max_tokens:
        return [text.strip()]

    sentences = _split_sentences(text)
    if len(sentences) > 1:
        merged: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for sentence in sentences:
            sentence_tokens = estimate_tokens(sentence)
            if current and current_tokens + sentence_tokens > max_tokens:
                merged.append(" ".join(current).strip())
                current = [sentence]
                current_tokens = sentence_tokens
            else:
                current.append(sentence)
                current_tokens += sentence_tokens
        if current:
            merged.append(" ".join(current).strip())

        if all(segment and estimate_tokens(segment) <= max_tokens for segment in merged):
            return _apply_overlap(merged, overlap_tokens)

    return _sliding_window(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens)


def _split_sentences(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        return lines
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def _apply_overlap(segments: list[str], overlap_tokens: int) -> list[str]:
    if overlap_tokens <= 0 or len(segments) <= 1:
        return segments
    overlapped = [segments[0]]
    for prev, curr in zip(segments, segments[1:], strict=False):
        tail = _tail_text(prev, overlap_tokens)
        overlapped.append(f"{tail} {curr}".strip() if tail else curr)
    return overlapped


def _tail_text(text: str, overlap_tokens: int) -> str:
    tokens = TOKEN_RE.findall(text)
    if not tokens:
        return ""
    return _untokenize(tokens[-overlap_tokens:])


def _sliding_window(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    tokens = TOKEN_RE.findall(text)
    if not tokens:
        return []
    windows: list[str] = []
    start = 0
    step = max(1, max_tokens - overlap_tokens)
    while start < len(tokens):
        window = tokens[start : start + max_tokens]
        windows.append(_untokenize(window))
        if start + max_tokens >= len(tokens):
            break
        start += step
    return windows


def _untokenize(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    return text.strip()


def _split_pages(content: str) -> list[tuple[int | None, str]]:
    if not PAGE_BREAK_RE.search(content):
        return [(None, content)]

    pages: list[tuple[int | None, str]] = []
    current_page = 1
    parts = re.split(PAGE_BREAK_RE, content)
    text_parts = parts[::2]
    page_numbers = parts[1::2]

    for idx, text in enumerate(text_parts):
        cleaned = text.strip()
        if cleaned:
            pages.append((current_page, cleaned))
        if idx < len(page_numbers):
            marker = page_numbers[idx]
            current_page = int(marker) if marker and marker.isdigit() else current_page + 1

    return pages


def _infer_title_from_text(text: str) -> str:
    line = text.splitlines()[0].strip()
    words = line.split()
    if len(words) <= 12:
        return line
    return " ".join(words[:12]).strip()
