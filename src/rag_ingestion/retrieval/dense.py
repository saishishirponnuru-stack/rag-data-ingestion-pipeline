"""Dense FAISS vector retriever with metadata filtering and vector reconstruction."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from rag_ingestion.config import EmbeddingConfig
from rag_ingestion.embeddings import BaseEmbedder, create_embedder
from rag_ingestion.retrieval.base import matches_metadata_filter, validate_top_k
from rag_ingestion.schemas import MetadataFilter, RetrievalHit
from rag_ingestion.vectorstore import FAISSVectorStore

logger = logging.getLogger(__name__)


class DenseRetriever:
    """Retrieves chunks using FAISS IndexFlatIP cosine similarity over dense embeddings."""

    strategy_name = "dense"

    def __init__(self, store: FAISSVectorStore, embedder: BaseEmbedder) -> None:
        self.store = store
        self.embedder = embedder
        self._chunk_idx_by_id: dict[str, int] = {
            ch.metadata.chunk_id: idx for idx, ch in enumerate(self.store.chunks)
        }

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path,
        embedder: BaseEmbedder | None = None,
        *,
        use_fake_embedder: bool = False,
    ) -> DenseRetriever:
        """Load a FAISSVectorStore from `index_dir` and pair it with a compatible embedder."""
        store = FAISSVectorStore.load(index_dir)
        active_embedder = embedder
        if active_embedder is None:
            use_fake = use_fake_embedder or (store.manifest.embedding_model == "fake-hash-embedder")
            active_embedder = create_embedder(
                EmbeddingConfig(
                    model_name=store.manifest.embedding_model,
                    dimension=store.manifest.embedding_dimension,
                    normalize_embeddings=store.manifest.normalize_embeddings,
                    use_fake=use_fake,
                )
            )
        return cls(store=store, embedder=active_embedder)

    def reconstruct_vectors(self, chunk_ids: list[str]) -> dict[str, np.ndarray]:
        """Reconstruct stored L2-normalized vectors from FAISS for the given chunk IDs."""
        vectors: dict[str, np.ndarray] = {}
        if self.store.index.ntotal == 0:
            return vectors

        for cid in chunk_ids:
            pos = self._chunk_idx_by_id.get(cid)
            if pos is None or pos >= self.store.index.ntotal:
                continue
            try:
                vec = np.asarray(self.store.index.reconstruct(pos), dtype=np.float32)
                vectors[cid] = vec
            except Exception as exc:  # pragma: no cover - defensive FAISS guard
                logger.debug("Could not reconstruct vector for chunk %s: %s", cid, exc)
        return vectors

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve top-k chunks matching `query` and optional `filters`."""
        validate_top_k(top_k)
        if not query or not query.strip():
            logger.debug("DenseRetriever received empty query; returning [].")
            return []
        if not self.store.chunks or self.store.index.ntotal == 0:
            logger.warning("DenseRetriever called on empty FAISS index.")
            return []

        if filters is None or filters.is_empty():
            return self.store.search(query, embedder=self.embedder, top_k=top_k)

        # Score all chunks when filtering so strict metadata filters never miss matches.
        all_hits = self.store.search(
            query,
            embedder=self.embedder,
            top_k=len(self.store.chunks),
        )
        filtered: list[RetrievalHit] = []
        for hit in all_hits:
            if not matches_metadata_filter(hit.chunk, filters):
                continue
            filtered.append(
                RetrievalHit(
                    rank=len(filtered) + 1,
                    score=hit.score,
                    chunk=hit.chunk,
                    parent_chunk=hit.parent_chunk,
                )
            )
            if len(filtered) >= top_k:
                break
        return filtered
