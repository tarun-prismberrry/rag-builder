"""Free local cross-encoder reranking (default: cross-encoder/ms-marco-MiniLM-L-6-v2)."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from typing import Protocol, runtime_checkable

from rag_builder.models import SearchResult

logger = logging.getLogger(__name__)


@runtime_checkable
class ResultReranker(Protocol):
    """Async reranker contract for ordering retrieved SearchResult candidates."""

    model_name: str
    is_loaded: bool

    async def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]: ...

    def warmup(self) -> None: ...


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _format_candidate_text(result: SearchResult) -> str:
    metadata = result.metadata or {}
    title = str(metadata.get("title") or "").strip()
    content = result.content.strip()
    if title and not content.startswith(title):
        return f"{title}\n{content[:1200]}"
    return content[:1200]


class CrossEncoderReranker:
    """In-process neural cross-encoder reranker with graceful fallback."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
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
                from sentence_transformers import CrossEncoder

                kwargs = {"device": self.device} if self.device else {}
                self._model = CrossEncoder(self.model_name, **kwargs)
            return self._model

    def warmup(self) -> None:
        """Eagerly load the local cross-encoder model into memory."""
        self._get_model()

    def _score_sync(self, query: str, candidate_texts: list[str]) -> list[float]:
        model = self._get_model()
        pairs = [(query, text) for text in candidate_texts]
        raw_scores = model.predict(pairs, show_progress_bar=False)
        return [float(score) for score in raw_scores]

    async def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Re-order candidate results by cross-encoder relevance while preserving cosine score."""
        if not results or len(results) <= 1:
            return results[:top_k]

        candidate_texts = [_format_candidate_text(item) for item in results]
        try:
            raw_scores = await asyncio.to_thread(self._score_sync, query, candidate_texts)
        except Exception as exc:
            logger.warning(
                "Cross-encoder rerank failed (%s); keeping vector order",
                type(exc).__name__,
            )
            return results[:top_k]

        scored: list[tuple[float, float, int, SearchResult]] = []
        for idx, (result, raw_score) in enumerate(zip(results, raw_scores, strict=False)):
            meta = dict(result.metadata or {})
            meta["rerank_logit"] = round(float(raw_score), 6)
            meta["rerank_score"] = round(_sigmoid(float(raw_score)), 6)
            updated = SearchResult(
                content=result.content,
                score=result.score,
                metadata=meta,
            )
            cosine_tiebreak = float(result.score) if result.score is not None else -1.0
            scored.append((float(raw_score), cosine_tiebreak, -idx, updated))

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in scored[:top_k]]
