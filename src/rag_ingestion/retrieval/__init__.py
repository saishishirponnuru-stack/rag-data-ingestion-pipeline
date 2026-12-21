"""Week 2 retrieval pipeline interfaces, registries, and concrete implementations."""

from __future__ import annotations

from rag_ingestion.config import RetrievalConfig
from rag_ingestion.embeddings import BaseEmbedder
from rag_ingestion.retrieval.base import (
    BaseRetriever,
    RetrieverFactory,
    RetrieverRegistry,
    matches_metadata_filter,
    validate_top_k,
)
from rag_ingestion.retrieval.bm25 import BM25Retriever, tokenize_for_bm25
from rag_ingestion.retrieval.context_resolver import ContextResolver, expand_sentence_window_text
from rag_ingestion.retrieval.dense import DenseRetriever
from rag_ingestion.retrieval.hybrid import (
    HybridRetriever,
    reciprocal_rank_fusion_hits,
    weighted_score_fusion_hits,
)
from rag_ingestion.retrieval.mmr import MMRRetriever, mmr_select
from rag_ingestion.retrieval.reranker import BaseReranker, CrossEncoderReranker, RerankRetriever
from rag_ingestion.vectorstore import FAISSVectorStore


def create_default_retriever_registry(
    *,
    store: FAISSVectorStore,
    embedder: BaseEmbedder,
    config: RetrievalConfig | None = None,
    reranker: BaseReranker | None = None,
) -> RetrieverRegistry:
    """Create a RetrieverRegistry wired to a loaded FAISSVectorStore and embedder."""
    cfg = config or RetrievalConfig()
    dense = DenseRetriever(store=store, embedder=embedder)
    bm25 = BM25Retriever.from_store(store)

    registry = RetrieverRegistry()
    registry.register("dense", lambda: dense)
    registry.register("bm25", lambda: bm25)
    registry.register(
        "hybrid",
        lambda: HybridRetriever(
            dense_retriever=dense,
            bm25_retriever=bm25,
            fusion_method=cfg.fusion_method,
            alpha=cfg.alpha,
            candidate_k=cfg.candidate_k,
        ),
    )
    registry.register(
        "mmr",
        lambda: MMRRetriever(
            base_retriever=dense,
            embedder=embedder,
            candidate_k=cfg.candidate_k,
            mmr_lambda=cfg.mmr_lambda,
            vector_provider=dense.reconstruct_vectors,
        ),
    )
    if reranker is not None:
        hybrid_base = HybridRetriever(
            dense_retriever=dense,
            bm25_retriever=bm25,
            fusion_method=cfg.fusion_method,
            alpha=cfg.alpha,
            candidate_k=cfg.candidate_k,
        )
        registry.register(
            "rerank",
            lambda: RerankRetriever(
                base_retriever=hybrid_base,
                reranker=reranker,
                candidate_k=cfg.candidate_k,
            ),
        )
    return registry


__all__ = [
    "BM25Retriever",
    "BaseReranker",
    "BaseRetriever",
    "ContextResolver",
    "CrossEncoderReranker",
    "DenseRetriever",
    "HybridRetriever",
    "MMRRetriever",
    "RerankRetriever",
    "RetrieverFactory",
    "RetrieverRegistry",
    "create_default_retriever_registry",
    "expand_sentence_window_text",
    "matches_metadata_filter",
    "mmr_select",
    "reciprocal_rank_fusion_hits",
    "tokenize_for_bm25",
    "validate_top_k",
    "weighted_score_fusion_hits",
]
