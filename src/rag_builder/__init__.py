"""RAG Builder SDK and Option A Knowledge Base microservice."""

from rag_builder.builder import RAGBuilder
from rag_builder.config import Config, get_settings
from rag_builder.models import Chunk, ParsedBlock, ParsedDocument, SearchResult

__version__ = "0.2.0"
__all__ = [
    "Chunk",
    "Config",
    "ParsedBlock",
    "ParsedDocument",
    "RAGBuilder",
    "SearchResult",
    "get_settings",
]
