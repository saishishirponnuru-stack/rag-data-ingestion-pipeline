"""Unit tests for deterministic chunk IDs and SHA-256 deduplication."""

from __future__ import annotations

from rag_ingestion.chunkers import HierarchicalChunker, RecursiveChunker, deduplicate_chunks
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.schemas import RawDocument


def test_chunk_ids_are_deterministic_across_runs() -> None:
    doc = RawDocument(
        doc_id="doc_det",
        source_file="det.txt",
        file_path="/tmp/det.txt",
        file_type="txt",
        text="Alpha policy rule. " * 30,
    )
    chunker = RecursiveChunker(ChunkingConfig(chunk_size=150, chunk_overlap=20))
    run1 = chunker.chunk_document(doc)
    run2 = chunker.chunk_document(doc)

    assert [c.metadata.chunk_id for c in run1] == [c.metadata.chunk_id for c in run2]
    assert [c.metadata.content_hash for c in run1] == [c.metadata.content_hash for c in run2]


def test_deduplicate_chunks_removes_whitespace_duplicates_and_prunes_unused_parents() -> None:
    doc_a = RawDocument(
        doc_id="doc_a",
        source_file="a.txt",
        file_path="/tmp/a.txt",
        file_type="txt",
        text="Repeated compliance clause for testing deduplication across files.",
    )
    doc_b = RawDocument(
        doc_id="doc_b",
        source_file="b.txt",
        file_path="/tmp/b.txt",
        file_type="txt",
        text="Repeated   compliance\nclause for testing deduplication across files.",
    )
    chunker = HierarchicalChunker(
        ChunkingConfig(
            hierarchical_parent_size=300,
            hierarchical_parent_overlap=0,
            hierarchical_child_size=200,
            hierarchical_child_overlap=0,
        )
    )
    chunks = chunker.chunk_documents([doc_a, doc_b])
    deduped, removed = deduplicate_chunks(chunks)

    children = [c for c in deduped if not c.is_parent]
    parents = [c for c in deduped if c.is_parent]

    assert removed == 1
    assert len(children) == 1
    assert children[0].metadata.source_file == "a.txt"
    assert len(parents) == 1
    assert parents[0].metadata.chunk_id == children[0].metadata.parent_id
