"""Free local text embeddings using sentence-transformers (all-MiniLM-L6-v2, 384-d)."""

from __future__ import annotations

import asyncio
import math
import threading
from typing import Protocol, runtime_checkable


@runtime_checkable
class TextEmbedder(Protocol):
    """Async embedding provider contract."""

    model_name: str
    embedding_dim: int
    is_loaded: bool

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...

    def warmup(self) -> None: ...


def normalize_vector(values: list[float]) -> list[float]:
    """L2-normalize a dense vector to unit length for cosine similarity."""
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero-norm embedding vector")
    return [float(v / norm) for v in values]


class SentenceTransformerEmbedder:
    """Thread-safe lazy-loaded SentenceTransformer embedder (default: all-MiniLM-L6-v2)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self.device = device
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                kwargs = {"device": self.device} if self.device else {}
                self._model = SentenceTransformer(self.model_name, **kwargs)
            return self._model

    def warmup(self) -> None:
        """Eagerly load the local embedding model into memory."""
        self._get_model()

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        encoded = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = encoded.tolist()
        if vectors and len(vectors[0]) != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch for '{self.model_name}': "
                f"expected {self.embedding_dim}, got {len(vectors[0])}"
            )
        return [[float(x) for x in vec] for vec in vectors]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into unit-normalized 384-dim vectors."""
        if not texts:
            return []
        return await asyncio.to_thread(self._encode_sync, texts)

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query into a unit-normalized 384-dim vector."""
        vectors = await self.embed_texts([query])
        return vectors[0]
