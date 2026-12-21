"""Unit tests for RerankRetriever, CrossEncoderReranker error handling, and ContextResolver."""

from __future__ import annotations

import pytest

from rag_ingestion.chunkers import build_chunk
from rag_ingestion.config import RetrievalConfig
from rag_ingestion.embeddings import FakeEmbedder
from rag_ingestion.retrieval import (
    BM25Retriever,
    ContextResolver,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    MMRRetriever,
    RerankRetriever,
    create_default_retriever_registry,
)
from rag_ingestion.schemas import Chunk, MetadataFilter, RawDocument, RetrievalHit
from rag_ingestion.vectorstore import FAISSVectorStore


class LexicalOverlapReranker:
    """Deterministic in-memory reranker scoring exact query-token overlap."""

    model_name = "lexical-overlap-test-reranker"

    def rerank(
        self,
        query: str,
        hits: list[RetrievalHit],
        top_k: int = 5,
    ) -> list[RetrievalHit]:
        q_words = set(query.lower().split())
        scored: list[tuple[float, str, RetrievalHit]] = []
        seen: set[str] = set()
        for hit in hits:
            cid = hit.chunk.metadata.chunk_id
            if cid in seen:
                continue
            seen.add(cid)
            c_words = set(hit.chunk.text.lower().split())
            overlap = float(len(q_words & c_words))
            scored.append((overlap, cid, hit))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [
            RetrievalHit(rank=i, score=score, chunk=h.chunk, parent_chunk=h.parent_chunk)
            for i, (score, _cid, h) in enumerate(scored[:top_k], start=1)
        ]


def test_rerank_retriever_reorders_and_truncates() -> None:
    doc = RawDocument(
        doc_id="d1",
        source_file="guide.md",
        file_path="/tmp/guide.md",
        file_type="md",
        text="placeholder",
    )
    c1 = build_chunk(
        doc=doc,
        strategy="recursive",
        index=0,
        text="Generic introduction without target keywords.",
        char_start=0,
        char_end=44,
    )
    c2 = build_chunk(
        doc=doc,
        strategy="recursive",
        index=1,
        text="Security audit logs retained 90 days in hot storage.",
        char_start=45,
        char_end=97,
    )
    hits = [RetrievalHit(rank=1, score=0.95, chunk=c1), RetrievalHit(rank=2, score=0.50, chunk=c2)]

    class StubBase:
        strategy_name = "stub"

        def retrieve(self, query: str, top_k: int = 5, filters: MetadataFilter | None = None) -> list[RetrievalHit]:
            return hits

    rerank_ret = RerankRetriever(StubBase(), LexicalOverlapReranker(), candidate_k=10)
    reranked = rerank_ret.retrieve("90 days hot storage audit logs", top_k=1)
    assert len(reranked) == 1
    assert reranked[0].chunk.metadata.chunk_id == c2.metadata.chunk_id
    assert rerank_ret.retrieve("", top_k=1) == []


def test_cross_encoder_invalid_model_raises_runtime_error() -> None:
    with pytest.raises(RuntimeError, match="Could not initialize CrossEncoder"):
        CrossEncoderReranker(model_name="nonexistent-org/definitely-missing-cross-encoder-xyz")


def test_context_resolver_parent_dedup_and_sentence_window() -> None:
    doc = RawDocument(
        doc_id="d1",
        source_file="manual.md",
        file_path="/tmp/manual.md",
        file_type="md",
        text="placeholder",
    )
    parent = build_chunk(
        doc=doc,
        strategy="hierarchical",
        index=0,
        text="Full parent block explaining retention and encryption.",
        char_start=0,
        char_end=54,
        is_parent=True,
    )
    child1 = build_chunk(
        doc=doc,
        strategy="hierarchical",
        index=0,
        text="Retention sentence.",
        char_start=0,
        char_end=19,
        parent_id=parent.metadata.chunk_id,
        window_before="Previous sentence.",
        window_after="Next sentence.",
    )
    child2 = build_chunk(
        doc=doc,
        strategy="hierarchical",
        index=1,
        text="Encryption sentence.",
        char_start=20,
        char_end=40,
        parent_id=parent.metadata.chunk_id,
    )

    raw_hits = [
        RetrievalHit(rank=1, score=0.9, chunk=child1),
        RetrievalHit(rank=2, score=0.8, chunk=child2),
    ]
    resolver = ContextResolver(parents={parent.metadata.chunk_id: parent})
    resolved = resolver.resolve_hits(
        raw_hits,
        resolve_parents=True,
        expand_sentence_window=True,
        deduplicate_parents=True,
    )
    # child1 and child2 share the same parent_id -> deduplicated to 1 hit!
    assert len(resolved) == 1
    assert resolved[0].parent_chunk is not None
    assert resolved[0].parent_chunk.metadata.chunk_id == parent.metadata.chunk_id
    assert (
        resolved[0].chunk.metadata.extra["expanded_text"]
        == "Previous sentence. Retention sentence. Next sentence."
    )
    # Original child1 metadata was not mutated in place.
    assert "expanded_text" not in child1.metadata.extra


def test_all_retrieval_strategies_resolve_hits_with_filters_and_windows() -> None:
    embedder = FakeEmbedder(dimension=64)
    doc = RawDocument(
        doc_id="integration-doc",
        source_file="manual.md",
        file_path="manual.md",
        file_type="md",
        text="Security audit logs stay in storage. Security audit logs.",
    )
    chunks = [
        build_chunk(
            doc=doc,
            strategy="sentence_window",
            index=i,
            text=text,
            char_start=i * 20,
            char_end=i * 20 + len(text),
            window_before="Previous context." if i else None,
            window_after="Following context.",
        )
        for i, text in enumerate(
            [
                "Security audit logs stay in storage. Security audit logs.",
                "Unrelated billing account details.",
                "A separate operations handbook covers deployment procedures.",
            ]
        )
    ]
    store = FAISSVectorStore.from_chunks(chunks, embedder, strategy="sentence_window")
    dense = DenseRetriever(store, embedder)
    bm25 = BM25Retriever.from_store(store)
    hybrid = HybridRetriever(dense, bm25)
    reranker = LexicalOverlapReranker()
    registry = create_default_retriever_registry(
        store=store,
        embedder=embedder,
        config=RetrievalConfig(top_k=1, candidate_k=2),
        reranker=reranker,
    )
    strategies = {
        "dense": dense,
        "bm25": bm25,
        "hybrid": hybrid,
        "mmr": MMRRetriever(dense, embedder, candidate_k=2,
                            vector_provider=dense.reconstruct_vectors),
        "rerank": registry.create("rerank"),
    }
    filter_ = MetadataFilter(source_file="manual.md")

    for retriever in strategies.values():
        hits = retriever.retrieve("security audit logs", top_k=1, filters=filter_)
        resolved = ContextResolver(parents=store.parents).resolve_hits(
            hits, resolve_parents=True, expand_sentence_window=True
        )
        assert len(resolved) == 1, f"{retriever.strategy_name} returned {hits!r}"
        assert resolved[0].rank == 1
        assert resolved[0].chunk.metadata.source_file == "manual.md"
        assert type(resolved[0].chunk) is Chunk
        assert resolved[0].score == hits[0].score
        assert "expanded_text" in resolved[0].chunk.metadata.extra


def test_canonical_chunk_model_is_shared_by_retrieval_modules() -> None:
    from rag_ingestion.schemas import Chunk

    doc = RawDocument(
        doc_id="canonical-test",
        source_file="canonical.md",
        file_path="canonical.md",
        file_type="md",
        text="Canonical chunk model.",
    )
    chunk = build_chunk(
        doc=doc,
        strategy="recursive",
        index=0,
        text=doc.text,
        char_start=0,
        char_end=len(doc.text),
    )
    hit = RetrievalHit(rank=1, score=0.75, chunk=chunk)
    resolved = ContextResolver().resolve_hits([hit])

    assert type(hit.chunk) is Chunk
    assert type(resolved[0].chunk) is Chunk
