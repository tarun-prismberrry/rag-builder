"""Unit tests for local document processors and structure-aware chunking."""

from __future__ import annotations

from pathlib import Path

import docx
import openpyxl
import pymupdf
import pytest

from rag_builder.chunker import (
    chunk_document,
    chunk_markdown,
    deterministic_chunk_id,
    estimate_tokens,
)
from rag_builder.config import Config
from rag_builder.models import ParsedBlock, ParsedDocument
from rag_builder.processors import (
    DocxProcessor,
    HTMLProcessor,
    PDFProcessor,
    TabularProcessor,
    TextProcessor,
    default_registry,
)


def test_default_registry_supports_expected_extensions(tmp_path: Path) -> None:
    supported = default_registry.supported_extensions()
    assert {".pdf", ".docx", ".html", ".htm", ".txt", ".md", ".csv", ".xlsx", ".xls"}.issubset(
        supported
    )

    unknown = tmp_path / "archive.bin"
    unknown.write_bytes(b"binary-bytes")
    with pytest.raises(ValueError, match="No processor for '.bin'"):
        default_registry.process(unknown, Config())


def test_text_processor_handles_markdown_and_bom(tmp_path: Path) -> None:
    md_path = tmp_path / "guide.md"
    md_path.write_text(
        "\ufeff# Refund Policy\n\nCustomers may request a refund within 30 days.\n\n"
        "## Digital Goods\n\nDigital keys are refundable prior to activation.\n",
        encoding="utf-8",
    )

    parsed = TextProcessor().process(md_path, Config())
    assert parsed.title == "Refund Policy"
    assert parsed.source_type == "markdown"
    assert len(parsed.blocks) >= 3
    assert parsed.blocks[0].heading_path == ["Refund Policy"]
    assert parsed.blocks[-1].heading_path == ["Refund Policy", "Digital Goods"]


def test_html_processor_strips_scripts_and_keeps_headings_and_tables(tmp_path: Path) -> None:
    html_path = tmp_path / "kb.html"
    html_path.write_text(
        """
        <html>
          <head>
            <title>SLA Tiers</title>
            <style>body { color: red; }</style>
            <script>alert("ignore me");</script>
          </head>
          <body>
            <h1>Support SLAs</h1>
            <p>Response targets vary by plan tier.</p>
            <table>
              <tr><th>Plan</th><th>First Response</th></tr>
              <tr><td>Enterprise</td><td>15 minutes</td></tr>
            </table>
          </body>
        </html>
        """,
        encoding="utf-8",
    )

    parsed = HTMLProcessor().process(html_path, Config())
    joined = "\n".join(block.text for block in parsed.blocks)
    assert parsed.title == "SLA Tiers"
    assert parsed.source_type == "html"
    assert "Support SLAs" in joined
    assert "Enterprise" in joined
    assert "alert(" not in joined
    assert "color: red" not in joined


def test_docx_processor_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "runbook.docx"
    document = docx.Document()
    document.add_heading("Incident Response", level=1)
    document.add_paragraph("Escalate P1 incidents to the on-call engineer immediately.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Severity"
    table.cell(0, 1).text = "Target"
    table.cell(1, 0).text = "P1"
    table.cell(1, 1).text = "15m"
    document.save(docx_path)

    parsed = DocxProcessor().process(docx_path, Config())
    joined = "\n".join(block.text for block in parsed.blocks)
    assert parsed.source_type == "docx"
    assert "Incident Response" in joined
    assert "on-call engineer" in joined
    assert "Severity" in joined
    assert "15m" in joined


def test_pdf_processor_extracts_multipage_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "handbook.pdf"
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text((72, 72), "Billing Overview\nInvoices are generated monthly on day one.")
    page2 = pdf.new_page()
    page2.insert_text((72, 72), "Late Fees\nGrace period lasts fourteen calendar days.")
    pdf.save(pdf_path)
    pdf.close()

    parsed = PDFProcessor().process(pdf_path, Config())
    joined = "\n".join(block.text for block in parsed.blocks)
    assert parsed.source_type == "pdf"
    assert "Invoices are generated monthly" in joined
    assert "Grace period lasts fourteen" in joined


def test_pdf_processor_rejects_empty_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    with pytest.raises(ValueError, match="No extractable text"):
        PDFProcessor().process(pdf_path, Config())


def test_tabular_processor_handles_csv_and_xlsx(tmp_path: Path) -> None:
    csv_path = tmp_path / "tiers.csv"
    csv_path.write_text(
        "Plan,Limit,Support\nStarter,10,Email\nEnterprise,1000,24x7 Phone\n",
        encoding="utf-8",
    )
    csv_doc = TabularProcessor().process(csv_path, Config())
    csv_text = "\n".join(block.text for block in csv_doc.blocks)
    assert csv_doc.source_type == "tabular"
    assert "Columns: Plan, Limit, Support" in csv_text
    assert "Enterprise" in csv_text

    xlsx_path = tmp_path / "matrix.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Escalation"
    ws.append(["Tier", "Owner"])
    ws.append(["Gold", "Tier-2"])
    wb.save(xlsx_path)
    wb.close()

    xlsx_doc = TabularProcessor().process(xlsx_path, Config())
    xlsx_text = "\n".join(block.text for block in xlsx_doc.blocks)
    assert xlsx_doc.source_type == "tabular"
    assert "Escalation" in xlsx_text
    assert "Tier-2" in xlsx_text


def test_chunk_markdown_sequential_indices_title_limit_and_coalescing() -> None:
    long_title = "Very Long Knowledge Base Title " * 20
    body = (
        "# Short Heading\n\n"
        + ("Customers can reset API keys in account settings. " * 25)
        + "\n\n## Second Section\n\n"
        + ("Webhook deliveries retry with exponential backoff. " * 25)
    )
    chunks = chunk_markdown(
        body,
        document_id="doc-123",
        max_tokens=90,
        overlap_tokens=15,
        title=long_title,
        access_level="internal_staff",
    )

    assert len(chunks) >= 3
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(len(chunk.title) <= 255 for chunk in chunks)
    assert all(chunk.access_level == "internal_staff" for chunk in chunks)
    # Heading coalescing avoids leaving "# Short Heading" isolated in its own tiny chunk
    assert "# Short Heading" in chunks[0].content
    assert "reset API keys" in chunks[0].content
    assert all(estimate_tokens(chunk.content) <= 130 for chunk in chunks)


def test_chunk_document_empty_blocks_and_deterministic_ids() -> None:
    empty_doc = ParsedDocument(title="Empty", source_type="text", blocks=[])
    assert chunk_document(empty_doc, document_id="doc-empty") == []

    doc = ParsedDocument(
        title="Doc",
        source_type="text",
        blocks=[ParsedBlock(text="Single factual block about SSO setup.", block_type="paragraph")],
    )
    chunks = chunk_document(doc, document_id="doc-1", access_level="admin_only")
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].access_level == "admin_only"

    id1 = deterministic_chunk_id("org-a", "doc-1", 0, chunks[0].content)
    id2 = deterministic_chunk_id("org-a", "doc-1", 0, chunks[0].content)
    id3 = deterministic_chunk_id("org-b", "doc-1", 0, chunks[0].content)
    id4 = deterministic_chunk_id("org-a", "doc-1", 1, chunks[0].content)
    assert id1 == id2
    assert id1 != id3
    assert id1 != id4
