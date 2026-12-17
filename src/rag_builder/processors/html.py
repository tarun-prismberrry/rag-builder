"""HTML processor using BeautifulSoup."""

from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup

from rag_builder.config import Config
from rag_builder.models import ParsedBlock, ParsedDocument


class HTMLProcessor:
    """Process HTML files into structured blocks, stripping navigation/chrome elements."""

    extensions = {".html", ".htm"}

    def process(self, file_path: Path, config: Config) -> ParsedDocument:
        html = file_path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        root = soup.find("main") or soup.find("article") or soup.body or soup
        heading_path: list[str] = []
        blocks: list[ParsedBlock] = []

        for tag in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table"]):
            text = tag.get_text(" ", strip=True)
            if not text:
                continue

            if tag.name.startswith("h"):
                level = int(tag.name[1])
                heading_path = heading_path[: max(level - 1, 0)]
                heading_path.append(text)
                blocks.append(
                    ParsedBlock(
                        text=text,
                        block_type="heading",
                        heading_path=list(heading_path),
                    )
                )
                continue

            block_type = (
                "table"
                if tag.name == "table"
                else "list_item"
                if tag.name == "li"
                else "paragraph"
            )
            prefix = "- " if tag.name == "li" else ""
            blocks.append(
                ParsedBlock(
                    text=prefix + text,
                    block_type=block_type,
                    heading_path=list(heading_path),
                )
            )

        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        elif blocks and blocks[0].block_type == "heading":
            title = blocks[0].text
        else:
            title = file_path.stem

        return ParsedDocument(
            title=title,
            source_type="html",
            blocks=blocks,
        )
