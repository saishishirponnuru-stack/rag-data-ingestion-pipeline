"""Chunker exports and default StrategyRegistry factory."""

from __future__ import annotations

from rag_ingestion.chunkers.base import (
    BaseChunker,
    StrategyRegistry,
    build_chunk,
    compute_content_hash,
    count_tokens,
    deduplicate_chunks,
    split_sentences,
)
from rag_ingestion.chunkers.fixed_size import FixedSizeChunker
from rag_ingestion.chunkers.hierarchical import HierarchicalChunker
from rag_ingestion.chunkers.recursive import RecursiveChunker
from rag_ingestion.chunkers.semantic import SemanticChunker
from rag_ingestion.chunkers.sentence_window import SentenceWindowChunker
from rag_ingestion.chunkers.structure_aware import StructureAwareChunker


def create_default_strategy_registry() -> StrategyRegistry:
    """Create a StrategyRegistry pre-loaded with all six Week 1 chunking strategies."""
    registry = StrategyRegistry()
    registry.register("fixed_size", lambda cfg, _emb: FixedSizeChunker(cfg))
    registry.register("recursive", lambda cfg, _emb: RecursiveChunker(cfg))
    registry.register("sentence_window", lambda cfg, _emb: SentenceWindowChunker(cfg))
    registry.register("structure_aware", lambda cfg, _emb: StructureAwareChunker(cfg))
    registry.register("semantic", lambda cfg, emb: SemanticChunker(cfg, embedder=emb))
    registry.register("hierarchical", lambda cfg, _emb: HierarchicalChunker(cfg))
    return registry


__all__ = [
    "BaseChunker",
    "FixedSizeChunker",
    "HierarchicalChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "SentenceWindowChunker",
    "StrategyRegistry",
    "StructureAwareChunker",
    "build_chunk",
    "compute_content_hash",
    "count_tokens",
    "create_default_strategy_registry",
    "deduplicate_chunks",
    "split_sentences",
]
