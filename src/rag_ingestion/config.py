"""Pydantic v2 configuration models for the RAG data ingestion pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def default_project_root() -> Path:
    """Resolve the repository root relative to this package or current working directory."""
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "pyproject.toml").exists():
        return package_root
    return Path.cwd()


class ChunkingConfig(BaseModel):
    """Configuration parameters for all six chunking strategies."""

    model_config = ConfigDict(frozen=False)

    chunk_size: int = Field(default=500, ge=50, description="Target chunk size in characters.")
    chunk_overlap: int = Field(default=75, ge=0, description="Target overlap in characters.")
    fixed_mode: Literal["char", "token"] = Field(
        default="char",
        description="Unit for FixedSizeChunker: 'char' or 'token'.",
    )
    token_chunk_size: int = Field(
        default=120,
        ge=16,
        description="Target chunk size in tokens when fixed_mode='token'.",
    )
    token_chunk_overlap: int = Field(
        default=18,
        ge=0,
        description="Overlap in tokens when fixed_mode='token'.",
    )
    sentence_window_neighbors: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Number of neighboring sentences stored in window_before/window_after.",
    )
    semantic_percentile_threshold: float = Field(
        default=20.0,
        gt=0.0,
        lt=100.0,
        description="Split at consecutive sentence similarity below this percentile.",
    )
    semantic_min_chunk_chars: int = Field(
        default=140,
        ge=20,
        description="Minimum character length before allowing a semantic split.",
    )
    semantic_max_chunk_chars: int = Field(
        default=750,
        ge=100,
        description="Hard upper character bound for semantic chunks.",
    )
    hierarchical_parent_size: int = Field(
        default=1100,
        ge=200,
        description="Target character size for hierarchical parent blocks.",
    )
    hierarchical_parent_overlap: int = Field(
        default=150,
        ge=0,
        description="Character overlap for hierarchical parent blocks.",
    )
    hierarchical_child_size: int = Field(
        default=275,
        ge=50,
        description="Target character size for indexed hierarchical child chunks.",
    )
    hierarchical_child_overlap: int = Field(
        default=40,
        ge=0,
        description="Character overlap for hierarchical child chunks.",
    )


class EmbeddingConfig(BaseModel):
    """Configuration for local dense embedding generation."""

    model_config = ConfigDict(frozen=False)

    model_name: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="HuggingFace sentence-transformers model identifier.",
    )
    batch_size: int = Field(default=32, ge=1)
    normalize_embeddings: bool = Field(default=True)
    dimension: int = Field(default=384, ge=8)
    seed: int = Field(default=42)
    use_fake: bool = Field(
        default=False,
        description="Use deterministic hash-based fake embedder for fast offline testing.",
    )


class IngestionConfig(BaseModel):
    """Top-level configuration for ingestion, storage, and evaluation paths."""

    model_config = ConfigDict(frozen=False)

    project_root: Path = Field(default_factory=default_project_root)
    raw_dir: Path | None = Field(default=None)
    eval_dataset_path: Path | None = Field(default=None)
    indexes_dir: Path | None = Field(default=None)
    reports_dir: Path | None = Field(default=None)
    charts_dir: Path | None = Field(default=None)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    deduplicate: bool = Field(default=True)
    top_k_default: int = Field(default=5, ge=1)

    def resolved_raw_dir(self) -> Path:
        return self.raw_dir or (self.project_root / "data" / "raw")

    def resolved_eval_dataset_path(self) -> Path:
        return self.eval_dataset_path or (self.project_root / "data" / "eval" / "eval_dataset.json")

    def resolved_indexes_dir(self) -> Path:
        return self.indexes_dir or (self.project_root / "artifacts" / "indexes")

    def resolved_reports_dir(self) -> Path:
        return self.reports_dir or (self.project_root / "artifacts" / "reports")

    def resolved_charts_dir(self) -> Path:
        return self.charts_dir or (self.project_root / "docs" / "images")


class BenchmarkConfig(BaseModel):
    """Configuration for multi-strategy benchmarking and ablation runs."""

    model_config = ConfigDict(frozen=False)

    strategies: list[str] = Field(
        default_factory=lambda: [
            "fixed_size",
            "recursive",
            "sentence_window",
            "structure_aware",
            "semantic",
            "hierarchical",
        ]
    )
    ablation_configs: list[tuple[int, int]] = Field(
        default_factory=lambda: [
            (256, 0),
            (256, 40),
            (512, 0),
            (512, 75),
            (1024, 150),
        ]
    )
    top_k: int = Field(default=5, ge=1)
    min_substring_match_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Minimum fraction of expected_substrings required for a chunk to count as relevant.",
    )


class RetrievalConfig(BaseModel):
    """Configuration for Week 2 retrieval, fusion, MMR, reranking, and context expansion."""

    model_config = ConfigDict(frozen=False)

    top_k: int = Field(default=5, ge=1, le=100, description="Final number of hits to return.")
    candidate_k: int = Field(
        default=20,
        ge=1,
        le=500,
        description="Candidate pool size fetched before fusion, MMR, or reranking.",
    )
    strategy: Literal["dense", "bm25", "hybrid", "mmr", "rerank"] = Field(
        default="hybrid",
        description="Active retrieval pipeline strategy.",
    )
    fusion_method: Literal["rrf", "weighted"] = Field(
        default="rrf",
        description="Score fusion method used by HybridRetriever.",
    )
    alpha: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Dense weight in weighted hybrid fusion (1 - alpha = sparse BM25 weight).",
    )
    mmr_lambda: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Relevance vs diversity trade-off in MMR (1.0 = pure relevance, 0.0 = max diversity).",
    )
    resolve_parents: bool = Field(
        default=True,
        description="Resolve parent_chunk for hierarchical child hits.",
    )
    expand_sentence_window: bool = Field(
        default=False,
        description="Expand sentence_window hits with window_before/window_after context.",
    )

    @model_validator(mode="after")
    def _validate_candidate_pool(self) -> RetrievalConfig:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k.")
        return self
