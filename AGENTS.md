# Workspace Rules & Architecture Guide (`rag-data-ingestion-pipeline`)

## Project Overview
This repository implements **Week 1: Multi-Strategy RAG Data Ingestion Pipeline** for the SelfAttention Generative AI Internship (Dec 13, 2026 – Jan 9, 2027), designed as the clean foundation for Weeks 2–4:
- **Week 1 (Current):** Multi-format document loading, text cleaning, 6 chunking strategies, SHA-256 deduplication, local embeddings (`BAAI/bge-small-en-v1.5`), FAISS indexing (`IndexFlatIP`), benchmark evaluation, and Streamlit Chunk Inspector (`app.py`).
- **Week 2 (Retrieval Pipelines):** Consumes `artifacts/indexes/<strategy>/manifest.json`, `index.faiss`, `chunks.jsonl`, and `parents.jsonl` without breaking Week 1 schemas or CLI commands.
- **Week 3 (Single Agent with Tools):** Wraps Week 2 retrievers as agent tools.
- **Week 4 (Multi-Agent Orchestration):** Coordinates specialized retrieval/synthesis agents over the same stable interfaces.

## Architecture & Module Boundaries
- `src/rag_ingestion/config.py`: Pydantic v2 settings (`IngestionConfig`, `ChunkingConfig`, `EmbeddingConfig`, `BenchmarkConfig`).
- `src/rag_ingestion/schemas.py`: Core data models (`RawDocument`, `Chunk`, `ChunkMetadata`, `RetrievalHit`, `StrategyMetrics`, `BenchmarkSummary`).
- `src/rag_ingestion/loaders/`: Format-specific loaders implementing `DocumentLoader` protocol + `cleaner.py` text normalization.
- `src/rag_ingestion/chunkers/`: 6 chunking strategies implementing `BaseChunker` + deterministic SHA-256 chunk IDs and deduplication.
- `src/rag_ingestion/embeddings/`: Local `sentence-transformers` wrapper + deterministic `FakeEmbedder` for fast offline unit tests.
- `src/rag_ingestion/vectorstore/`: `FAISSVectorStore` (`IndexFlatIP` on L2-normalized vectors) + `chunks.jsonl` / `parents.jsonl` / `manifest.json`.
- `src/rag_ingestion/evaluation/`: Ingestion + retrieval metrics (`Hit@1/3/5`, `Recall@5`, `MRR`, `NDCG@5`), strategy benchmark + ablation runner, and Matplotlib chart generation.
- `src/rag_ingestion/pipeline.py` & `cli.py`: End-to-end orchestrator and Typer CLI (`rag-ingest` / `python -m rag_ingestion.cli`).

## Coding Standards
1. **Python 3.12+** with full type hints (`from __future__ import annotations` where helpful) and concise docstrings on every public class and function.
2. **Pydantic v2** for all configuration and data contracts (`model_dump`, `model_validate`, `ConfigDict`).
3. **`pathlib.Path` everywhere** for filesystem paths—never concatenate OS path strings manually.
4. **Explicit UTF-8 encoding (`encoding="utf-8"`)** on every text file read/write for Windows 11 compatibility.
5. **Ruff** formatting and linting (`line-length = 100`, clean imports, no unused variables).
6. **Zero paid APIs or cloud dependencies** in core ingestion—everything runs 100% locally and offline-capable once the HuggingFace embedding model is cached.

## Verification Commands
Run inside the activated `.venv` (`.venv\Scripts\Activate.ps1` on Windows PowerShell):
- `ruff check .`
- `pytest -v` (or `pytest -m "not slow"` for fast CI/offline checks)
- `python -m rag_ingestion.cli generate-corpus`
- `python -m rag_ingestion.cli ingest --strategy all`
- `python -m rag_ingestion.cli benchmark`

## Strict Anti-Hallucination Rule
NEVER invent, estimate, or extrapolate metrics, test counts, benchmark scores, latencies, or file sizes in `README.md`, `docs/`, or any report. Always run the pipeline and read the actual generated JSON/CSV files in `artifacts/reports/` before documenting any numbers.
