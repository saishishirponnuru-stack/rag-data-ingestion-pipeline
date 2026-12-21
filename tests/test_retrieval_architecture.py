"""Unit tests for Week 2 Phase 1 core retrieval schemas, configs, and interfaces."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_ingestion.chunkers import build_chunk
from rag_ingestion.config import RetrievalConfig
from rag_ingestion.retrieval import (
    BaseRetriever,
    RetrieverRegistry,
    matches_metadata_filter,
    validate_top_k,
)
from rag_ingestion.schemas import (
    MetadataFilter,
    RawDocument,
    RetrievalBenchmarkResult,
    RetrievalHit,
)


def _sample_chunk(
    *,
    source_file: str = "cloud_security_policy.md",
    file_type: str = "md",
    page_number: int | None = None,
    heading_path: str | None = "Security Policy > Data Retention",
    text: str = "Security audit logs remain in hot storage for 90 days.",
) -> object:
    doc = RawDocument(
        doc_id="doc1",
        source_file=source_file,
        file_path=f"/tmp/{source_file}",
        file_type=file_type,
        text=text,
    )
    return build_chunk(
        doc=doc,
        strategy="structure_aware",
        index=0,
        text=text,
        char_start=0,
        char_end=len(text),
        page_number=page_number,
        heading_path=heading_path,
    )


def test_retrieval_config_defaults_and_validation() -> None:
    cfg = RetrievalConfig()
    assert cfg.top_k == 5
    assert cfg.candidate_k == 20
    assert cfg.strategy == "hybrid"
    assert cfg.fusion_method == "rrf"
    assert cfg.alpha == 0.5
    assert cfg.mmr_lambda == 0.5
    assert cfg.resolve_parents is True
    assert cfg.expand_sentence_window is False

    with pytest.raises(ValidationError, match="candidate_k must be greater than or equal to top_k"):
        RetrievalConfig(top_k=10, candidate_k=5)

    with pytest.raises(ValidationError):
        RetrievalConfig(alpha=1.5)

    with pytest.raises(ValidationError):
        RetrievalConfig(mmr_lambda=-0.1)

    with pytest.raises(ValidationError):
        RetrievalConfig(strategy="unknown")  # type: ignore[arg-type]


def test_metadata_filter_validation_and_matching() -> None:
    with pytest.raises(ValidationError, match="min_tokens must be less than or equal to max_tokens"):
        MetadataFilter(min_tokens=50, max_tokens=10)

    with pytest.raises(ValidationError):
        MetadataFilter(page_number=0)

    chunk = _sample_chunk(page_number=2)
    assert matches_metadata_filter(chunk, None) is True
    assert matches_metadata_filter(chunk, MetadataFilter()) is True
    assert matches_metadata_filter(chunk, MetadataFilter(source_file="cloud_security_policy.md")) is True
    assert matches_metadata_filter(chunk, MetadataFilter(source_file="other.md")) is False
    assert matches_metadata_filter(chunk, MetadataFilter(file_type="MD")) is True
    assert matches_metadata_filter(chunk, MetadataFilter(page_number=2)) is True
    assert matches_metadata_filter(chunk, MetadataFilter(page_number=3)) is False
    assert matches_metadata_filter(chunk, MetadataFilter(heading_path_contains="retention")) is True
    assert matches_metadata_filter(chunk, MetadataFilter(heading_path_contains="billing")) is False
    assert matches_metadata_filter(chunk, MetadataFilter(min_tokens=1, max_tokens=100)) is True
    assert matches_metadata_filter(chunk, MetadataFilter(min_tokens=500)) is False


def test_retrieval_benchmark_result_validation() -> None:
    res = RetrievalBenchmarkResult(
        retrieval_strategy="hybrid_rrf",
        index_strategy="sentence_window",
        hit_at_1=0.9,
        hit_at_3=0.95,
        hit_at_5=1.0,
        recall_at_5=0.85,
        mrr=0.92,
        ndcg_at_5=0.88,
        mean_query_latency_ms=14.2,
        num_queries=24,
    )
    assert res.retrieval_strategy == "hybrid_rrf"
    assert res.num_queries == 24

    with pytest.raises(ValidationError):
        RetrievalBenchmarkResult(
            retrieval_strategy="bad",
            hit_at_1=1.2,
            hit_at_3=0.5,
            hit_at_5=0.5,
            recall_at_5=0.5,
            mrr=0.5,
            ndcg_at_5=0.5,
            mean_query_latency_ms=1.0,
            num_queries=1,
        )


def test_retriever_registry_and_protocol() -> None:
    class DummyRetriever:
        strategy_name = "dummy"

        def retrieve(
            self,
            query: str,
            top_k: int = 5,
            filters: MetadataFilter | None = None,
        ) -> list[RetrievalHit]:
            validate_top_k(top_k)
            return []

    registry = RetrieverRegistry()
    registry.register("dummy", lambda: DummyRetriever())

    assert registry.available() == ["dummy"]
    assert registry.get("dummy") is not None
    assert registry.get("missing") is None

    instance = registry.create("dummy")
    assert isinstance(instance, BaseRetriever)
    assert instance.retrieve("test query", top_k=3) == []

    with pytest.raises(ValueError, match="top_k must be >= 1"):
        instance.retrieve("test query", top_k=0)

    with pytest.raises(ValueError, match="Unknown retrieval strategy"):
        registry.create("nonexistent")

    with pytest.raises(ValueError, match="non-empty string"):
        registry.register("  ", lambda: DummyRetriever())
