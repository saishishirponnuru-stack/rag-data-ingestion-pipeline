"""Multi-strategy RAG Data Ingestion Pipeline package."""

from rag_ingestion.config import (
    BenchmarkConfig,
    ChunkingConfig,
    EmbeddingConfig,
    IngestionConfig,
)
from rag_ingestion.schemas import (
    AblationResult,
    BenchmarkSummary,
    Chunk,
    ChunkMetadata,
    RawDocument,
    RetrievalHit,
    StrategyMetrics,
)

__version__ = "0.1.0"

__all__ = [
    "AblationResult",
    "BenchmarkConfig",
    "BenchmarkSummary",
    "Chunk",
    "ChunkMetadata",
    "ChunkingConfig",
    "EmbeddingConfig",
    "IngestionConfig",
    "RawDocument",
    "RetrievalHit",
    "StrategyMetrics",
    "__version__",
]
