"""End-to-end RAG data ingestion orchestrator: load -> clean -> chunk -> dedup -> embed -> index."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from rag_ingestion.chunkers import create_default_strategy_registry, deduplicate_chunks
from rag_ingestion.config import IngestionConfig
from rag_ingestion.embeddings import BaseEmbedder, create_embedder
from rag_ingestion.loaders import create_default_registry
from rag_ingestion.schemas import RawDocument
from rag_ingestion.vectorstore import FAISSVectorStore


class IngestionPipeline:
    """Coordinates document loading, chunking, SHA-256 deduplication, embedding, and FAISS storage."""

    def __init__(
        self,
        config: IngestionConfig | None = None,
        embedder: BaseEmbedder | None = None,
    ) -> None:
        self.config = config or IngestionConfig()
        self.loader_registry = create_default_registry()
        self.strategy_registry = create_default_strategy_registry()
        self.embedder: BaseEmbedder = embedder or create_embedder(self.config.embedding)

    def load_documents(self, raw_dir: Path | None = None) -> list[RawDocument]:
        """Load and clean all supported documents from the raw corpus directory."""
        target_dir = raw_dir or self.config.resolved_raw_dir()
        return self.loader_registry.load_directory(target_dir)

    def available_strategies(self) -> list[str]:
        """Return all registered chunking strategy names."""
        return self.strategy_registry.available()

    def _chunking_params_for(self, strategy: str) -> dict[str, Any]:
        c = self.config.chunking
        if strategy == "fixed_size":
            return {
                "fixed_mode": c.fixed_mode,
                "chunk_size": c.token_chunk_size if c.fixed_mode == "token" else c.chunk_size,
                "chunk_overlap": (
                    c.token_chunk_overlap if c.fixed_mode == "token" else c.chunk_overlap
                ),
            }
        if strategy == "semantic":
            return {
                "percentile_threshold": c.semantic_percentile_threshold,
                "min_chunk_chars": c.semantic_min_chunk_chars,
                "max_chunk_chars": c.semantic_max_chunk_chars,
            }
        if strategy == "hierarchical":
            return {
                "parent_size": c.hierarchical_parent_size,
                "parent_overlap": c.hierarchical_parent_overlap,
                "child_size": c.hierarchical_child_size,
                "child_overlap": c.hierarchical_child_overlap,
            }
        if strategy == "sentence_window":
            return {
                "chunk_size": c.chunk_size,
                "chunk_overlap": c.chunk_overlap,
                "window_neighbors": c.sentence_window_neighbors,
            }
        return {"chunk_size": c.chunk_size, "chunk_overlap": c.chunk_overlap}

    def ingest_strategy(
        self,
        strategy: str,
        docs: list[RawDocument] | None = None,
        save: bool = True,
        index_dir: Path | None = None,
    ) -> tuple[FAISSVectorStore, float, int]:
        """Run the full ingestion pipeline for one chunking strategy."""
        loaded_docs = docs if docs is not None else self.load_documents()
        chunker = self.strategy_registry.create(
            strategy,
            config=self.config.chunking,
            embedder=self.embedder,
        )

        t0 = time.perf_counter()
        raw_chunks = chunker.chunk_documents(loaded_docs)
        duplicates_removed = 0
        if self.config.deduplicate:
            final_chunks, duplicates_removed = deduplicate_chunks(raw_chunks)
        else:
            final_chunks = raw_chunks

        store = FAISSVectorStore.from_chunks(
            chunks=final_chunks,
            embedder=self.embedder,
            strategy=strategy,
            duplicates_removed=duplicates_removed,
            chunking_params=self._chunking_params_for(strategy),
        )

        if save:
            target_dir = index_dir or (self.config.resolved_indexes_dir() / strategy)
            store.save(target_dir)

        elapsed_sec = round(time.perf_counter() - t0, 4)
        return store, elapsed_sec, duplicates_removed

    def ingest_all(
        self,
        strategies: list[str] | None = None,
        save: bool = True,
    ) -> dict[str, tuple[FAISSVectorStore, float, int]]:
        """Load the corpus once and ingest across all requested strategies."""
        docs = self.load_documents()
        target_strategies = strategies or self.available_strategies()
        results: dict[str, tuple[FAISSVectorStore, float, int]] = {}
        for strategy in target_strategies:
            results[strategy] = self.ingest_strategy(strategy, docs=docs, save=save)
        return results
