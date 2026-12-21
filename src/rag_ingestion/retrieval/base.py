"""Base retrieval protocol, metadata filter predicate, and retriever registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from rag_ingestion.schemas import Chunk, MetadataFilter, RetrievalHit


@runtime_checkable
class BaseRetriever(Protocol):
    """Protocol implemented by all Week 2 retrieval strategies."""

    strategy_name: str

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve ranked chunks matching `query` and optional `filters`."""
        ...


RetrieverFactory = Callable[..., BaseRetriever]


class RetrieverRegistry:
    """Registry mapping retrieval strategy names to factory callables."""

    def __init__(self) -> None:
        self._factories: dict[str, RetrieverFactory] = {}

    def register(self, name: str, factory: RetrieverFactory) -> None:
        """Register a retriever factory under `name`."""
        if not name or not name.strip():
            raise ValueError("Retriever name must be a non-empty string.")
        self._factories[name] = factory

    def available(self) -> list[str]:
        """Return all registered retrieval strategy names."""
        return list(self._factories.keys())

    def get(self, name: str) -> RetrieverFactory | None:
        """Look up a registered factory by name, returning None if absent."""
        return self._factories.get(name)

    def create(self, name: str, **kwargs: Any) -> BaseRetriever:
        """Instantiate a registered retriever by name."""
        factory = self._factories.get(name)
        if factory is None:
            valid = ", ".join(self.available()) or "<none>"
            raise ValueError(f"Unknown retrieval strategy '{name}'. Available: {valid}")
        return factory(**kwargs)


def validate_top_k(top_k: int) -> None:
    """Validate that `top_k` is a positive integer."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")


def matches_metadata_filter(chunk: Chunk, filters: MetadataFilter | None) -> bool:
    """Return True if `chunk.metadata` satisfies all non-None fields in `filters`."""
    if filters is None or filters.is_empty():
        return True

    meta = chunk.metadata
    if filters.source_file is not None and meta.source_file != filters.source_file:
        return False
    if filters.file_type is not None and meta.file_type.lower() != filters.file_type.lower():
        return False
    if filters.page_number is not None and meta.page_number != filters.page_number:
        return False
    if filters.heading_path_contains is not None:
        heading = meta.heading_path or ""
        if filters.heading_path_contains.lower() not in heading.lower():
            return False
    if filters.min_tokens is not None and meta.token_count < filters.min_tokens:
        return False
    if filters.max_tokens is not None and meta.token_count > filters.max_tokens:
        return False
    return True
