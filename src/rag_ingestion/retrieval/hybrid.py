"""Hybrid dense + sparse BM25 retriever with RRF and weighted score fusion."""

from __future__ import annotations

import logging
from typing import Literal

from rag_ingestion.retrieval.base import BaseRetriever, validate_top_k
from rag_ingestion.schemas import MetadataFilter, RetrievalHit

logger = logging.getLogger(__name__)
DEFAULT_RRF_K: int = 60


def _min_max_normalize(hits: list[RetrievalHit]) -> dict[str, float]:
    """Normalize hit scores per backend into [0.0, 1.0] keyed by chunk_id."""
    if not hits:
        return {}
    scores = [h.score for h in hits]
    min_s = min(scores)
    max_s = max(scores)
    span = max_s - min_s
    if span <= 1e-12:
        return {h.chunk.metadata.chunk_id: (1.0 if max_s > 0.0 else 0.0) for h in hits}
    return {
        h.chunk.metadata.chunk_id: (h.score - min_s) / span
        for h in hits
    }


def reciprocal_rank_fusion_hits(
    dense_hits: list[RetrievalHit],
    sparse_hits: list[RetrievalHit],
    *,
    alpha: float = 0.5,
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int = 5,
) -> list[RetrievalHit]:
    """Combine dense and sparse rankings using weighted Reciprocal Rank Fusion (RRF)."""
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    validate_top_k(top_k)

    dense_weight = 2.0 * alpha
    sparse_weight = 2.0 * (1.0 - alpha)

    scores: dict[str, float] = {}
    best_hit: dict[str, RetrievalHit] = {}

    for hit in dense_hits:
        cid = hit.chunk.metadata.chunk_id
        best_hit.setdefault(cid, hit)
        scores[cid] = scores.get(cid, 0.0) + (dense_weight / float(rrf_k + hit.rank))

    for hit in sparse_hits:
        cid = hit.chunk.metadata.chunk_id
        if cid not in best_hit:
            best_hit[cid] = hit
        elif best_hit[cid].parent_chunk is None and hit.parent_chunk is not None:
            best_hit[cid] = RetrievalHit(
                rank=best_hit[cid].rank,
                score=best_hit[cid].score,
                chunk=best_hit[cid].chunk,
                parent_chunk=hit.parent_chunk,
            )
        scores[cid] = scores.get(cid, 0.0) + (sparse_weight / float(rrf_k + hit.rank))

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    return [
        RetrievalHit(
            rank=idx,
            score=float(scores[cid]),
            chunk=best_hit[cid].chunk,
            parent_chunk=best_hit[cid].parent_chunk,
        )
        for idx, cid in enumerate(ordered_ids[:top_k], start=1)
    ]


def weighted_score_fusion_hits(
    dense_hits: list[RetrievalHit],
    sparse_hits: list[RetrievalHit],
    *,
    alpha: float = 0.5,
    top_k: int = 5,
) -> list[RetrievalHit]:
    """Combine dense and sparse candidates via min-max normalized linear weighting."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    validate_top_k(top_k)

    norm_dense = _min_max_normalize(dense_hits)
    norm_sparse = _min_max_normalize(sparse_hits)

    best_hit: dict[str, RetrievalHit] = {}
    for hit in dense_hits + sparse_hits:
        cid = hit.chunk.metadata.chunk_id
        if cid not in best_hit:
            best_hit[cid] = hit
        elif best_hit[cid].parent_chunk is None and hit.parent_chunk is not None:
            best_hit[cid] = RetrievalHit(
                rank=best_hit[cid].rank,
                score=best_hit[cid].score,
                chunk=best_hit[cid].chunk,
                parent_chunk=hit.parent_chunk,
            )

    fused_scores: dict[str, float] = {
        cid: (alpha * norm_dense.get(cid, 0.0)) + ((1.0 - alpha) * norm_sparse.get(cid, 0.0))
        for cid in best_hit
    }
    ordered_ids = sorted(fused_scores.keys(), key=lambda cid: (-fused_scores[cid], cid))
    return [
        RetrievalHit(
            rank=idx,
            score=float(fused_scores[cid]),
            chunk=best_hit[cid].chunk,
            parent_chunk=best_hit[cid].parent_chunk,
        )
        for idx, cid in enumerate(ordered_ids[:top_k], start=1)
    ]


class HybridRetriever:
    """Combines dense vector retrieval and sparse BM25 retrieval with graceful fallback."""

    strategy_name = "hybrid"

    def __init__(
        self,
        dense_retriever: BaseRetriever,
        bm25_retriever: BaseRetriever,
        *,
        fusion_method: Literal["rrf", "weighted"] = "rrf",
        alpha: float = 0.5,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int = 20,
    ) -> None:
        if fusion_method not in {"rrf", "weighted"}:
            raise ValueError(f"Unsupported fusion_method '{fusion_method}'.")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
        if rrf_k < 1:
            raise ValueError(f"rrf_k must be >= 1, got {rrf_k}.")
        if candidate_k < 1:
            raise ValueError(f"candidate_k must be >= 1, got {candidate_k}.")

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.fusion_method = fusion_method
        self.alpha = alpha
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve and fuse top-k candidates from dense and BM25 backends."""
        validate_top_k(top_k)
        if not query or not query.strip():
            return []

        pool_k = max(self.candidate_k, top_k)
        dense_hits: list[RetrievalHit] = []
        sparse_hits: list[RetrievalHit] = []
        dense_failed = False
        sparse_failed = False

        try:
            dense_hits = self.dense_retriever.retrieve(query, top_k=pool_k, filters=filters)
        except Exception as exc:
            dense_failed = True
            logger.warning("Dense backend failed during hybrid retrieval: %s", exc)

        try:
            sparse_hits = self.bm25_retriever.retrieve(query, top_k=pool_k, filters=filters)
        except Exception as exc:
            sparse_failed = True
            logger.warning("BM25 backend failed during hybrid retrieval: %s", exc)

        if dense_failed and sparse_failed:
            raise RuntimeError("Both dense and BM25 retrieval backends failed.")
        if dense_failed:
            return sparse_hits[:top_k]
        if sparse_failed:
            return dense_hits[:top_k]

        if self.fusion_method == "weighted":
            return weighted_score_fusion_hits(
                dense_hits,
                sparse_hits,
                alpha=self.alpha,
                top_k=top_k,
            )
        return reciprocal_rank_fusion_hits(
            dense_hits,
            sparse_hits,
            alpha=self.alpha,
            rrf_k=self.rrf_k,
            top_k=top_k,
        )
