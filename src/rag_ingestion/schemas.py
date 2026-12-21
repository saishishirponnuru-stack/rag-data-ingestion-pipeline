"""Pydantic v2 data schemas shared across loaders, chunkers, vector store, and evaluation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RawDocument(BaseModel):
    """Normalized source document produced by a DocumentLoader."""

    model_config = ConfigDict(frozen=False)

    doc_id: str
    source_file: str
    file_path: str
    file_type: str
    text: str
    pages: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional page-level segments for paginated documents (e.g. PDF).",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkMetadata(BaseModel):
    """Provenance and structural metadata attached to every generated chunk."""

    model_config = ConfigDict(frozen=False)

    doc_id: str
    chunk_id: str
    strategy: str
    source_file: str
    file_type: str
    page_number: int | None = None
    heading_path: str | None = None
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    char_count: int = Field(ge=0)
    token_count: int = Field(ge=0)
    parent_id: str | None = None
    window_before: str | None = None
    window_after: str | None = None
    content_hash: str
    extra: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable text unit (or parent block) with full provenance metadata."""

    model_config = ConfigDict(frozen=False)

    text: str
    metadata: ChunkMetadata
    is_parent: bool = False


class RetrievalHit(BaseModel):
    """Ranked search result returned by FAISSVectorStore."""

    model_config = ConfigDict(frozen=False)

    rank: int = Field(ge=1)
    score: float
    chunk: Chunk
    parent_chunk: Chunk | None = None


class IndexManifest(BaseModel):
    """Metadata manifest persisted alongside each strategy's FAISS index."""

    model_config = ConfigDict(frozen=False)

    schema_version: str = "1.0"
    strategy: str
    embedding_model: str
    embedding_dimension: int
    normalize_embeddings: bool
    chunk_count: int
    parent_count: int = 0
    duplicates_removed: int = 0
    created_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    chunking_params: dict[str, Any] = Field(default_factory=dict)


class EvalQuestion(BaseModel):
    """Single golden benchmark question grounded in the local corpus."""

    model_config = ConfigDict(frozen=False)

    id: str
    question: str
    expected_source: str
    expected_substrings: list[str]
    question_type: str


class StrategyMetrics(BaseModel):
    """Combined ingestion quality and retrieval quality metrics for one strategy."""

    model_config = ConfigDict(frozen=False)

    strategy: str
    eval_mode: str = "standard"
    chunk_count: int
    parent_count: int = 0
    duplicates_removed: int = 0
    char_min: int
    char_mean: float
    char_median: float
    char_p95: float
    char_max: int
    token_mean: float
    token_max: int
    mid_sentence_break_rate: float
    ingestion_time_sec: float
    index_size_kb: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    mean_query_latency_ms: float
    parent_resolution_rate: float | None = None


class AblationResult(BaseModel):
    """Result row for recursive chunk-size and overlap ablation."""

    model_config = ConfigDict(frozen=False)

    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    char_mean: float
    mid_sentence_break_rate: float
    ingestion_time_sec: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    mean_query_latency_ms: float


class BenchmarkSummary(BaseModel):
    """Full benchmark output persisted to results.json."""

    model_config = ConfigDict(frozen=False)

    generated_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    embedding_model: str
    eval_question_count: int
    min_substring_match_ratio: float
    strategies: list[StrategyMetrics]
    ablation: list[AblationResult]
    best_strategy_by_mrr: str
    best_strategy_by_ndcg5: str


class MetadataFilter(BaseModel):
    """Declarative metadata filter applied during or after retrieval."""

    model_config = ConfigDict(frozen=False)

    source_file: str | None = Field(default=None, min_length=1)
    file_type: str | None = Field(default=None, min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    heading_path_contains: str | None = Field(default=None, min_length=1)
    min_tokens: int | None = Field(default=None, ge=0)
    max_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_token_bounds(self) -> MetadataFilter:
        if (
            self.min_tokens is not None
            and self.max_tokens is not None
            and self.min_tokens > self.max_tokens
        ):
            raise ValueError("min_tokens must be less than or equal to max_tokens.")
        return self

    def is_empty(self) -> bool:
        """Return True when no filter criteria are set."""
        return all(
            val is None
            for val in (
                self.source_file,
                self.file_type,
                self.page_number,
                self.heading_path_contains,
                self.min_tokens,
                self.max_tokens,
            )
        )


class RetrievalBenchmarkResult(BaseModel):
    """Evaluation metrics recorded for a single Week 2 retrieval pipeline."""

    model_config = ConfigDict(frozen=False)

    retrieval_strategy: str
    index_strategy: str = "sentence_window"
    hit_at_1: float = Field(ge=0.0, le=1.0)
    hit_at_3: float = Field(ge=0.0, le=1.0)
    hit_at_5: float = Field(ge=0.0, le=1.0)
    recall_at_5: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    ndcg_at_5: float = Field(ge=0.0, le=1.0)
    mean_query_latency_ms: float = Field(ge=0.0)
    num_queries: int = Field(ge=1)
