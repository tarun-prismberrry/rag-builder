"""Local Word (.docx) processor using python-docx (zero external API calls)."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from rag_builder.config import Config
from rag_builder.models import ParsedBlock, ParsedDocument


class DocxProcessor:
    """Process Word documents into ordered heading, paragraph, and table blocks."""

    extensions = {".docx"}

    def process(self, file_path: Path, config: Config) -> ParsedDocument:
        doc = Document(file_path)
        heading_path: list[str] = []
        title = ""
        blocks: list[ParsedBlock] = []

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                block_text = " ".join(
                    part.strip() for part in (r.text for r in para.runs) if part and part.strip()
                ).strip() or para.text.strip()
                if not block_text:
                    continue

                style = para.style.name if para.style else ""
                block_type = "paragraph"
                block_heading_path = list(heading_path)
                if style.startswith("Heading"):
                    level = int(style[-1]) if style[-1].isdigit() else 1
                    heading_path = heading_path[: max(level - 1, 0)]
                    heading_path.append(block_text)
                    block_heading_path = list(heading_path)
                    block_type = "heading"
                    if not title and level == 1:
                        title = block_text
                elif not title:
                    title = block_text.splitlines()[0][:120]

                blocks.append(
                    ParsedBlock(
                        text=block_text,
                        block_type=block_type,
                        heading_path=block_heading_path,
                    )
                )
            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                md_table = self._table_to_markdown(table)
                if md_table:
                    blocks.append(
                        ParsedBlock(
                            text=md_table,
                            block_type="table",
                            heading_path=list(heading_path),
                        )
                    )

        return ParsedDocument(
            title=title or file_path.stem,
            source_type="docx",
            blocks=blocks,
        )

    def _table_to_markdown(self, table: Table) -> str:
        rows: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            rows.append("| " + " | ".join(cells) + " |")
        if rows and len(table.rows) > 0:
            num_cols = len(table.rows[0].cells)
            header_sep = "| " + " | ".join(["---"] * num_cols) + " |"
            rows.insert(1, header_sep)
        return "\n".join(rows)
