"""Unit tests for HybridRetriever (RRF, weighted fusion, failover) and MMR diversity."""

from __future__ import annotations

import numpy as np
import pytest

from rag_ingestion.chunkers import build_chunk
from rag_ingestion.embeddings import FakeEmbedder
from rag_ingestion.retrieval import (
    HybridRetriever,
    MMRRetriever,
    mmr_select,
    reciprocal_rank_fusion_hits,
    weighted_score_fusion_hits,
)
from rag_ingestion.schemas import MetadataFilter, RawDocument, RetrievalHit


def _make_hit(cid_seed: str, rank: int, score: float, text: str) -> RetrievalHit:
    doc = RawDocument(
        doc_id=cid_seed,
        source_file="doc.md",
        file_path="/tmp/doc.md",
        file_type="md",
        text=text,
    )
    chunk = build_chunk(
        doc=doc,
        strategy="recursive",
        index=rank,
        text=text,
        char_start=0,
        char_end=len(text),
    )
    return RetrievalHit(rank=rank, score=score, chunk=chunk)


def test_rrf_math_and_deduplication() -> None:
    h_a_dense = _make_hit("a", 1, 0.9, "Alpha retention rule")
    h_b_dense = _make_hit("b", 2, 0.8, "Beta encryption rule")
    h_b_sparse = _make_hit("b", 1, 12.0, "Beta encryption rule")
    h_c_sparse = _make_hit("c", 2, 8.0, "Gamma quota rule")

    # Make sure h_b_dense and h_b_sparse share exact chunk_id
    h_b_sparse = RetrievalHit(rank=1, score=12.0, chunk=h_b_dense.chunk)

    fused = reciprocal_rank_fusion_hits(
        [h_a_dense, h_b_dense],
        [h_b_sparse, h_c_sparse],
        alpha=0.5,
        rrf_k=60,
        top_k=5,
    )
    # Chunk B appears at rank 2 (dense) + rank 1 (sparse) -> 1/62 + 1/61
    assert len(fused) == 3
    assert fused[0].chunk.metadata.chunk_id == h_b_dense.chunk.metadata.chunk_id
    expected_b = (1.0 / 62.0) + (1.0 / 61.0)
    assert fused[0].score == pytest.approx(expected_b)


def test_weighted_fusion_respects_alpha() -> None:
    h1 = _make_hit("d1", 1, 0.9, "Dense top")
    h2 = _make_hit("d2", 2, 0.1, "Dense low")
    s1 = _make_hit("s1", 1, 10.0, "Sparse top")
    s2 = _make_hit("s2", 2, 2.0, "Sparse low")

    dense_only = weighted_score_fusion_hits([h1, h2], [s1, s2], alpha=1.0, top_k=2)
    assert dense_only[0].chunk.metadata.chunk_id == h1.chunk.metadata.chunk_id

    sparse_only = weighted_score_fusion_hits([h1, h2], [s1, s2], alpha=0.0, top_k=2)
    assert sparse_only[0].chunk.metadata.chunk_id == s1.chunk.metadata.chunk_id


def test_hybrid_backend_failure_graceful_degradation() -> None:
    h_ok = _make_hit("ok", 1, 0.88, "Surviving result")

    class FailingRetriever:
        strategy_name = "failing"

        def retrieve(self, query: str, top_k: int = 5, filters: MetadataFilter | None = None) -> list[RetrievalHit]:
            raise ConnectionError("Backend unavailable")

    class WorkingRetriever:
        strategy_name = "working"

        def retrieve(self, query: str, top_k: int = 5, filters: MetadataFilter | None = None) -> list[RetrievalHit]:
            return [h_ok]

    hybrid_dense_down = HybridRetriever(FailingRetriever(), WorkingRetriever())
    res1 = hybrid_dense_down.retrieve("test", top_k=3)
    assert len(res1) == 1
    assert res1[0].chunk.metadata.chunk_id == h_ok.chunk.metadata.chunk_id

    hybrid_sparse_down = HybridRetriever(WorkingRetriever(), FailingRetriever())
    res2 = hybrid_sparse_down.retrieve("test", top_k=3)
    assert len(res2) == 1

    hybrid_both_down = HybridRetriever(FailingRetriever(), FailingRetriever())
    with pytest.raises(RuntimeError, match="Both dense and BM25"):
        hybrid_both_down.retrieve("test", top_k=3)


def test_mmr_balances_relevance_and_diversity() -> None:
    h1 = _make_hit("h1", 1, 0.99, "First near-duplicate chunk")
    h2 = _make_hit("h2", 2, 0.98, "Second near-duplicate chunk")
    h3 = _make_hit("h3", 3, 0.70, "Orthogonal diverse chunk")

    q_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vectors = {
        h1.chunk.metadata.chunk_id: np.array([0.99, 0.10, 0.0], dtype=np.float32),
        h2.chunk.metadata.chunk_id: np.array([0.98, 0.12, 0.0], dtype=np.float32),
        h3.chunk.metadata.chunk_id: np.array([0.65, 0.0, 0.76], dtype=np.float32),
    }

    pure_rel = mmr_select(q_vec, [h1, h2, h3], vectors, top_k=2, mmr_lambda=1.0)
    assert [h.chunk.metadata.chunk_id for h in pure_rel] == [
        h1.chunk.metadata.chunk_id,
        h2.chunk.metadata.chunk_id,
    ]

    diverse = mmr_select(q_vec, [h1, h2, h3], vectors, top_k=2, mmr_lambda=0.2)
    assert [h.chunk.metadata.chunk_id for h in diverse] == [
        h1.chunk.metadata.chunk_id,
        h3.chunk.metadata.chunk_id,
    ]


def test_mmr_retriever_handles_small_candidate_pool_and_vector_provider() -> None:
    embedder = FakeEmbedder(dimension=64)
    h1 = _make_hit("c1", 1, 0.9, "Kubernetes autoscaling policy")

    class StaticRetriever:
        strategy_name = "static"

        def retrieve(self, query: str, top_k: int = 5, filters: MetadataFilter | None = None) -> list[RetrievalHit]:
            return [h1]

    provided_calls: list[list[str]] = []

    def provider(cids: list[str]) -> dict[str, np.ndarray]:
        provided_calls.append(cids)
        return {cids[0]: embedder.embed_query(h1.chunk.text)}

    mmr = MMRRetriever(StaticRetriever(), embedder=embedder, candidate_k=10, vector_provider=provider)
    hits = mmr.retrieve("Kubernetes", top_k=5)
    assert len(hits) == 1
    assert provided_calls == [[h1.chunk.metadata.chunk_id]]
    assert mmr.retrieve("   ", top_k=5) == []
