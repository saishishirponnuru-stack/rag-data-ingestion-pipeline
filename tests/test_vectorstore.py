"""Unit tests for FAISSVectorStore build, search, parent resolution, and save/load round-trip."""

from __future__ import annotations

from pathlib import Path

from rag_ingestion.chunkers import HierarchicalChunker
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.embeddings import FakeEmbedder
from rag_ingestion.schemas import RawDocument
from rag_ingestion.vectorstore import FAISSVectorStore


def test_faiss_save_load_roundtrip_and_parent_resolution(tmp_path: Path) -> None:
    doc = RawDocument(
        doc_id="d1",
        source_file="guide.md",
        file_path="/tmp/guide.md",
        file_type="md",
        text=(
            "Kubernetes autoscaling policies monitor CPU and custom metrics every 15 seconds. "
            "Database backup snapshots run nightly at 02:00 UTC with AES-256 encryption. "
            "API rate limits enforce 600 requests per minute on the Standard Team tier."
        ),
    )
    cfg = ChunkingConfig(
        hierarchical_parent_size=400,
        hierarchical_parent_overlap=0,
        hierarchical_child_size=120,
        hierarchical_child_overlap=0,
    )
    chunks = HierarchicalChunker(cfg).chunk_document(doc)
    embedder = FakeEmbedder(dimension=128)
    store = FAISSVectorStore.from_chunks(
        chunks=chunks,
        embedder=embedder,
        strategy="hierarchical",
        duplicates_removed=0,
    )

    save_dir = tmp_path / "hierarchical"
    size_kb = store.save(save_dir)
    assert size_kb > 0
    assert (save_dir / "index.faiss").exists()
    assert (save_dir / "chunks.jsonl").exists()
    assert (save_dir / "parents.jsonl").exists()
    assert (save_dir / "manifest.json").exists()

    reloaded = FAISSVectorStore.load(save_dir)
    assert reloaded.manifest.chunk_count == store.manifest.chunk_count
    assert reloaded.manifest.parent_count == store.manifest.parent_count

    hits = reloaded.search("AES-256 encryption database backup", embedder=embedder, top_k=2)
    assert len(hits) == 2
    assert "AES-256" in hits[0].chunk.text
    assert hits[0].parent_chunk is not None
    assert "Kubernetes" in hits[0].parent_chunk.text


def test_empty_vector_store_search_returns_empty_list() -> None:
    embedder = FakeEmbedder(dimension=64)
    store = FAISSVectorStore.from_chunks(chunks=[], embedder=embedder, strategy="recursive")
    assert store.search("anything", embedder=embedder, top_k=5) == []
