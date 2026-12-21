"""Unit tests for DenseRetriever, BM25Retriever, and MetadataFilter integration."""

from __future__ import annotations

from pathlib import Path

from rag_ingestion.chunkers import build_chunk
from rag_ingestion.embeddings import FakeEmbedder
from rag_ingestion.retrieval import BM25Retriever, DenseRetriever, tokenize_for_bm25
from rag_ingestion.schemas import Chunk, MetadataFilter, RawDocument
from rag_ingestion.vectorstore import FAISSVectorStore


def _build_sample_store() -> tuple[FAISSVectorStore, FakeEmbedder]:
    chunks: list[Chunk] = []
    specs = [
        ("security.md", "md", 1, "Security > Retention", "Security audit logs remain for 90 days in hot storage."),
        ("security.md", "md", 2, "Security > RBAC", "Break-glass role_sec_admin requires dual-party approval."),
        ("api.md", "md", None, "API > Errors", "Error FILE_LIMIT_EXCEEDED is returned when PDF exceeds 100 MB."),
        ("postmortem.txt", "txt", None, None, "Incident INC-2026-1142 caused 95 minutes of elevated latency."),
    ]
    for idx, (src, ftype, page, heading, text) in enumerate(specs):
        doc = RawDocument(
            doc_id=f"d{idx}",
            source_file=src,
            file_path=f"/tmp/{src}",
            file_type=ftype,
            text=text,
        )
        chunks.append(
            build_chunk(
                doc=doc,
                strategy="structure_aware",
                index=idx,
                text=text,
                char_start=0,
                char_end=len(text),
                page_number=page,
                heading_path=heading,
            )
        )
    embedder = FakeEmbedder(dimension=128)
    store = FAISSVectorStore.from_chunks(chunks=chunks, embedder=embedder, strategy="structure_aware")
    return store, embedder


def test_dense_retriever_search_filtering_and_reconstruct(tmp_path: Path) -> None:
    store, embedder = _build_sample_store()
    index_dir = tmp_path / "structure_aware"
    store.save(index_dir)

    dense = DenseRetriever.from_index_dir(index_dir, embedder=embedder)
    assert dense.retrieve("   ", top_k=3) == []

    hits = dense.retrieve("90 days security audit logs", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.metadata.source_file == "security.md"

    filtered = dense.retrieve(
        "security",
        top_k=5,
        filters=MetadataFilter(source_file="security.md", page_number=2),
    )
    assert len(filtered) == 1
    assert "role_sec_admin" in filtered[0].chunk.text

    vecs = dense.reconstruct_vectors([hits[0].chunk.metadata.chunk_id])
    assert hits[0].chunk.metadata.chunk_id in vecs
    assert vecs[hits[0].chunk.metadata.chunk_id].shape == (128,)


def test_dense_and_bm25_empty_index_behavior() -> None:
    embedder = FakeEmbedder(dimension=64)
    empty_store = FAISSVectorStore.from_chunks(chunks=[], embedder=embedder, strategy="recursive")
    dense = DenseRetriever(store=empty_store, embedder=embedder)
    bm25 = BM25Retriever.from_store(empty_store)

    assert dense.retrieve("anything", top_k=3) == []
    assert bm25.retrieve("anything", top_k=3) == []


def test_bm25_tokenizer_and_identifier_retrieval() -> None:
    assert "file_limit_exceeded" in tokenize_for_bm25("FILE_LIMIT_EXCEEDED")
    assert "limit" in tokenize_for_bm25("FILE_LIMIT_EXCEEDED")

    store, _ = _build_sample_store()
    bm25 = BM25Retriever.from_store(store)
    assert bm25.retrieve("", top_k=3) == []
    assert bm25.retrieve("!!!", top_k=3) == []

    hits = bm25.retrieve("FILE_LIMIT_EXCEEDED", top_k=3)
    assert len(hits) == 1
    assert hits[0].chunk.metadata.source_file == "api.md"

    heading_filtered = bm25.retrieve(
        "approval",
        top_k=5,
        filters=MetadataFilter(heading_path_contains="RBAC"),
    )
    assert len(heading_filtered) == 1
    assert "role_sec_admin" in heading_filtered[0].chunk.text
