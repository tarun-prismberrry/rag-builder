"""Document processors package."""

from rag_builder.processors.base import DocumentProcessor
from rag_builder.processors.docx import DocxProcessor
from rag_builder.processors.html import HTMLProcessor
from rag_builder.processors.pdf import PDFProcessor
from rag_builder.processors.registry import ProcessorRegistry
from rag_builder.processors.tabular import TabularProcessor
from rag_builder.processors.text import TextProcessor

default_registry = ProcessorRegistry()
default_registry.register(PDFProcessor())
default_registry.register(DocxProcessor())
default_registry.register(HTMLProcessor())
default_registry.register(TabularProcessor())
default_registry.register(TextProcessor())

__all__ = [
    "DocumentProcessor",
    "DocxProcessor",
    "HTMLProcessor",
    "PDFProcessor",
    "ProcessorRegistry",
    "TabularProcessor",
    "TextProcessor",
    "default_registry",
]
