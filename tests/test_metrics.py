"""Hand-verified mathematical tests for IR retrieval metrics and evaluation helpers."""

from __future__ import annotations

import math

import pytest

from rag_ingestion.chunkers import build_chunk
from rag_ingestion.embeddings import FakeEmbedder
from rag_ingestion.evaluation import (
    compute_hit_at_k,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    evaluate_vector_store,
    is_chunk_relevant,
    is_mid_sentence_break,
)
from rag_ingestion.schemas import EvalQuestion, RawDocument
from rag_ingestion.vectorstore import FAISSVectorStore


def test_exact_hand_verified_ir_metrics() -> None:
    # Ranked list: rank 1 miss, rank 2 hit, rank 3 miss, rank 4 hit, rank 5 miss
    relevances = [False, True, False, True, False]
    total_relevant = 3

    assert compute_hit_at_k(relevances, 1) == 0.0
    assert compute_hit_at_k(relevances, 3) == 1.0
    assert compute_hit_at_k(relevances, 5) == 1.0
    assert compute_recall_at_k(relevances, total_relevant, 5) == pytest.approx(2.0 / 3.0)
    assert compute_mrr(relevances) == pytest.approx(0.5)

    expected_dcg = (1.0 / math.log2(2 + 1)) + (1.0 / math.log2(4 + 1))
    expected_idcg = (
        (1.0 / math.log2(1 + 1))
        + (1.0 / math.log2(2 + 1))
        + (1.0 / math.log2(3 + 1))
    )
    assert compute_ndcg_at_k(relevances, total_relevant, 5) == pytest.approx(
        expected_dcg / expected_idcg
    )


def test_mid_sentence_break_and_substring_relevance() -> None:
    doc = RawDocument(
        doc_id="d",
        source_file="policy.md",
        file_path="/tmp/policy.md",
        file_type="md",
        text="placeholder",
    )
    broken = build_chunk(
        doc=doc,
        strategy="fixed_size",
        index=0,
        text="continuation mid sentence without ending",
        char_start=0,
        char_end=40,
    )
    clean = build_chunk(
        doc=doc,
        strategy="sentence_window",
        index=1,
        text="Security audit logs remain in hot storage for 90 days.",
        char_start=0,
        char_end=54,
    )
    assert is_mid_sentence_break(broken) is True
    assert is_mid_sentence_break(clean) is False

    q = EvalQuestion(
        id="Q1",
        question="Retention days?",
        expected_source="policy.md",
        expected_substrings=["90 days", "hot storage"],
        question_type="factual",
    )
    assert is_chunk_relevant("policy.md", clean.text, q, min_substring_match_ratio=0.5) is True
    assert is_chunk_relevant("other.md", clean.text, q, min_substring_match_ratio=0.5) is False


def test_evaluate_vector_store_child_only_vs_parent_resolved() -> None:
    doc = RawDocument(
        doc_id="d1",
        source_file="spec.md",
        file_path="/tmp/spec.md",
        file_type="md",
        text="Full context block.",
    )
    parent = build_chunk(
        doc=doc,
        strategy="hierarchical",
        index=0,
        text="Retention is 90 days hot storage and 365 days cold archive.",
        char_start=0,
        char_end=59,
        is_parent=True,
    )
    child = build_chunk(
        doc=doc,
        strategy="hierarchical",
        index=0,
        text="Retention is 90 days hot storage.",
        char_start=0,
        char_end=33,
        parent_id=parent.metadata.chunk_id,
        is_parent=False,
    )
    embedder = FakeEmbedder(dimension=64)
    store = FAISSVectorStore.from_chunks(
        chunks=[parent, child],
        embedder=embedder,
        strategy="hierarchical",
    )
    questions = [
        EvalQuestion(
            id="Q_P",
            question="90 days hot storage and 365 days archive",
            expected_source="spec.md",
            expected_substrings=["90 days", "365 days"],
            question_type="multi",
        )
    ]

    child_only = evaluate_vector_store(
        store=store,
        embedder=embedder,
        questions=questions,
        ingestion_time_sec=0.1,
        index_size_kb=10.0,
        min_substring_match_ratio=1.0,
        resolve_parents=False,
        eval_mode="child_only",
    )
    parent_resolved = evaluate_vector_store(
        store=store,
        embedder=embedder,
        questions=questions,
        ingestion_time_sec=0.1,
        index_size_kb=10.0,
        min_substring_match_ratio=1.0,
        resolve_parents=True,
        eval_mode="parent_resolved",
    )
    assert child_only.hit_at_1 == 0.0
    assert parent_resolved.hit_at_1 == 1.0
    assert parent_resolved.parent_resolution_rate == 1.0
