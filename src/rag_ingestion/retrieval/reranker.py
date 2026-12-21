"""Cross-encoder second-stage reranking with in-process model caching."""

from __future__ import annotations

import logging
import os
from typing import Any, Protocol, runtime_checkable

from rag_ingestion.retrieval.base import BaseRetriever, validate_top_k
from rag_ingestion.schemas import MetadataFilter, RetrievalHit

logger = logging.getLogger(__name__)
_CROSS_ENCODER_CACHE: dict[tuple[str, str], Any] = {}


@runtime_checkable
class BaseReranker(Protocol):
    """Protocol for second-stage query-document rerankers."""

    model_name: str

    def rerank(
        self,
        query: str,
        hits: list[RetrievalHit],
        top_k: int = 5,
    ) -> list[RetrievalHit]:
        """Score and reorder `hits` against `query`, returning top `top_k`."""
        ...


class CrossEncoderReranker:
    """Local HuggingFace sentence-transformers CrossEncoder reranker (CPU-compatible)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = self._load_model(model_name, device)

    @staticmethod
    def _load_model(model_name: str, device: str) -> Any:
        cache_key = (model_name, device)
        if cache_key in _CROSS_ENCODER_CACHE:
            return _CROSS_ENCODER_CACHE[cache_key]

        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device=device)
        except Exception as exc:
            logger.error("Failed to load CrossEncoder model '%s': %s", model_name, exc)
            raise RuntimeError(f"Could not initialize CrossEncoder '{model_name}': {exc}") from exc

        _CROSS_ENCODER_CACHE[cache_key] = model
        return model

    def rerank(
        self,
        query: str,
        hits: list[RetrievalHit],
        top_k: int = 5,
    ) -> list[RetrievalHit]:
        """Score `(query, chunk.text)` pairs and return deduplicated top-k hits."""
        validate_top_k(top_k)
        if not query or not query.strip() or not hits:
            return []

        deduped: list[RetrievalHit] = []
        seen_ids: set[str] = set()
        for hit in hits:
            cid = hit.chunk.metadata.chunk_id
            if cid not in seen_ids:
                seen_ids.add(cid)
                deduped.append(hit)

        pairs = [(query, hit.chunk.text) for hit in deduped]
        try:
            raw_scores = self._model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.error("CrossEncoder inference failed on %d pairs: %s", len(pairs), exc)
            raise RuntimeError(f"CrossEncoder inference failed: {exc}") from exc

        scored = sorted(
            zip(deduped, raw_scores, strict=True),
            key=lambda item: (-float(item[1]), item[0].chunk.metadata.chunk_id),
        )
        return [
            RetrievalHit(
                rank=idx,
                score=float(score),
                chunk=hit.chunk,
                parent_chunk=hit.parent_chunk,
            )
            for idx, (hit, score) in enumerate(scored[:top_k], start=1)
        ]


class RerankRetriever:
    """Two-stage retriever pairing a fast first-stage retriever with a CrossEncoderReranker."""

    strategy_name = "rerank"

    def __init__(
        self,
        base_retriever: BaseRetriever,
        reranker: BaseReranker,
        *,
        candidate_k: int = 20,
    ) -> None:
        if candidate_k < 1:
            raise ValueError(f"candidate_k must be >= 1, got {candidate_k}.")
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievalHit]:
        """Fetch `candidate_k` candidates and rerank them to `top_k`."""
        validate_top_k(top_k)
        if not query or not query.strip():
            return []

        pool_k = max(self.candidate_k, top_k)
        candidates = self.base_retriever.retrieve(query, top_k=pool_k, filters=filters)
        if not candidates:
            return []
        return self.reranker.rerank(query, candidates, top_k=top_k)
