"""Maximal Marginal Relevance (MMR) diversity-aware candidate selection."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from rag_ingestion.embeddings import BaseEmbedder
from rag_ingestion.retrieval.base import BaseRetriever, validate_top_k
from rag_ingestion.schemas import MetadataFilter, RetrievalHit

logger = logging.getLogger(__name__)


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def mmr_select(
    query_vector: np.ndarray,
    candidates: list[RetrievalHit],
    candidate_vectors: dict[str, np.ndarray],
    *,
    top_k: int = 5,
    mmr_lambda: float = 0.5,
) -> list[RetrievalHit]:
    """Select top-k diverse yet relevant hits via Maximal Marginal Relevance."""
    validate_top_k(top_k)
    if not 0.0 <= mmr_lambda <= 1.0:
        raise ValueError(f"mmr_lambda must be in [0.0, 1.0], got {mmr_lambda}.")
    if not candidates:
        return []

    # Deduplicate candidate pool by chunk_id while preserving first-seen order.
    deduped: list[RetrievalHit] = []
    seen_ids: set[str] = set()
    for hit in candidates:
        cid = hit.chunk.metadata.chunk_id
        if cid not in seen_ids:
            seen_ids.add(cid)
            deduped.append(hit)

    q_vec = _normalize_vec(query_vector)
    norm_vecs: dict[str, np.ndarray] = {
        cid: _normalize_vec(vec) for cid, vec in candidate_vectors.items()
    }
    query_sims: dict[str, float] = {}
    for hit in deduped:
        cid = hit.chunk.metadata.chunk_id
        vec = norm_vecs.get(cid)
        query_sims[cid] = float(np.dot(q_vec, vec)) if vec is not None else float(hit.score)

    selected_hits: list[RetrievalHit] = []
    selected_vecs: list[np.ndarray] = []
    remaining = list(deduped)

    while remaining and len(selected_hits) < top_k:
        best_idx = 0
        best_mmr = -float("inf")

        for idx, hit in enumerate(remaining):
            cid = hit.chunk.metadata.chunk_id
            rel = query_sims[cid]
            if not selected_hits:
                mmr_score = rel
            else:
                cand_vec = norm_vecs.get(cid)
                if cand_vec is not None and selected_vecs:
                    max_redundancy = max(float(np.dot(cand_vec, s_vec)) for s_vec in selected_vecs)
                else:
                    max_redundancy = 0.0
                mmr_score = (mmr_lambda * rel) - ((1.0 - mmr_lambda) * max_redundancy)

            if mmr_score > best_mmr + 1e-12:
                best_mmr = mmr_score
                best_idx = idx

        chosen = remaining.pop(best_idx)
        chosen_cid = chosen.chunk.metadata.chunk_id
        if chosen_cid in norm_vecs:
            selected_vecs.append(norm_vecs[chosen_cid])
        selected_hits.append(
            RetrievalHit(
                rank=len(selected_hits) + 1,
                score=float(best_mmr),
                chunk=chosen.chunk,
                parent_chunk=chosen.parent_chunk,
            )
        )

    return selected_hits


class MMRRetriever:
    """Two-stage retriever applying Maximal Marginal Relevance over a base candidate pool."""

    strategy_name = "mmr"

    def __init__(
        self,
        base_retriever: BaseRetriever,
        embedder: BaseEmbedder,
        *,
        candidate_k: int = 20,
        mmr_lambda: float = 0.5,
        vector_provider: Callable[[list[str]], dict[str, np.ndarray]] | None = None,
    ) -> None:
        if candidate_k < 1:
            raise ValueError(f"candidate_k must be >= 1, got {candidate_k}.")
        if not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError(f"mmr_lambda must be in [0.0, 1.0], got {mmr_lambda}.")

        self.base_retriever = base_retriever
        self.embedder = embedder
        self.candidate_k = candidate_k
        self.mmr_lambda = mmr_lambda
        self.vector_provider = vector_provider

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievalHit]:
        """Fetch `candidate_k` hits from `base_retriever` and diversify with MMR."""
        validate_top_k(top_k)
        if not query or not query.strip():
            return []

        pool_k = max(self.candidate_k, top_k)
        candidates = self.base_retriever.retrieve(query, top_k=pool_k, filters=filters)
        if not candidates:
            return []

        chunk_ids = [h.chunk.metadata.chunk_id for h in candidates]
        vectors: dict[str, np.ndarray] = (
            self.vector_provider(chunk_ids) if self.vector_provider is not None else {}
        )

        # Embed only candidates whose vectors were not reconstructed from FAISS.
        missing_hits = [h for h in candidates if h.chunk.metadata.chunk_id not in vectors]
        if missing_hits:
            embedded = self.embedder.embed_documents([h.chunk.text for h in missing_hits])
            for hit, vec in zip(missing_hits, embedded, strict=True):
                vectors[hit.chunk.metadata.chunk_id] = vec

        q_vec = self.embedder.embed_query(query)
        return mmr_select(
            q_vec,
            candidates,
            vectors,
            top_k=top_k,
            mmr_lambda=self.mmr_lambda,
        )
