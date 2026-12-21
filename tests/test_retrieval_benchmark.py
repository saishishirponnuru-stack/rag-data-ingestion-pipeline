"""Integration tests for Week 2 retrieval evaluation, benchmark reports, and CLI."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from rag_ingestion.cli import app
from rag_ingestion.config import EmbeddingConfig, IngestionConfig, RetrievalConfig
from rag_ingestion.corpus_generator import generate_corpus_and_eval
from rag_ingestion.embeddings import FakeEmbedder
from rag_ingestion.evaluation import evaluate_retriever, run_retrieval_benchmark
from rag_ingestion.pipeline import IngestionPipeline
from rag_ingestion.retrieval import DenseRetriever
from rag_ingestion.schemas import EvalQuestion

runner = CliRunner()


def test_evaluate_retriever_handles_zero_relevant_queries(tmp_path: Path) -> None:
    cfg = IngestionConfig(
        project_root=tmp_path,
        embedding=EmbeddingConfig(use_fake=True),
    )
    generate_corpus_and_eval(cfg)
    embedder = FakeEmbedder()
    pipeline = IngestionPipeline(config=cfg, embedder=embedder)
    store, _, _ = pipeline.ingest_strategy("sentence_window", save=True)
    dense = DenseRetriever(store=store, embedder=embedder)

    unmatched_q = EvalQuestion(
        id="Q_NONE",
        question="Nonexistent topic xyzzy",
        expected_source="nonexistent_file.pdf",
        expected_substrings=["xyzzy_not_in_corpus"],
        question_type="missing",
    )
    res = evaluate_retriever(
        retriever=dense,
        retrieval_strategy="dense",
        store=store,
        questions=[unmatched_q],
        top_k=5,
    )
    assert res.hit_at_1 == 0.0
    assert res.hit_at_5 == 0.0
    assert res.recall_at_5 == 0.0
    assert res.mrr == 0.0
    assert res.ndcg_at_5 == 0.0
    assert res.num_queries == 1


def test_end_to_end_ingestion_to_retrieval_and_cli(tmp_path: Path) -> None:
    cfg = IngestionConfig(
        project_root=tmp_path,
        embedding=EmbeddingConfig(use_fake=True),
    )
    generate_corpus_and_eval(cfg)
    embedder = FakeEmbedder()
    pipeline = IngestionPipeline(config=cfg, embedder=embedder)
    pipeline.ingest_strategy("sentence_window", save=True)

    results = run_retrieval_benchmark(
        ingestion_config=cfg,
        retrieval_config=RetrievalConfig(top_k=5, candidate_k=15),
        index_strategy="sentence_window",
        embedder=embedder,
        include_reranker=False,
        render_chart=True,
    )
    strategies = {r.retrieval_strategy for r in results}
    assert strategies == {"dense", "bm25", "hybrid_rrf", "hybrid_weighted", "mmr"}
    assert (tmp_path / "artifacts" / "reports" / "retrieval_results.csv").exists()
    assert (tmp_path / "artifacts" / "reports" / "retrieval_results.json").exists()
    assert (tmp_path / "artifacts" / "reports" / "retrieval_report.md").exists()
    assert (tmp_path / "docs" / "images" / "retrieval_pipeline_comparison.png").exists()

    res_ret = runner.invoke(
        app,
        [
            "retrieve",
            "Security Audit Logs 90 days",
            "--index-strategy",
            "sentence_window",
            "--retriever",
            "hybrid",
            "--fake-embeddings",
            "--root",
            str(tmp_path),
        ],
    )
    assert res_ret.exit_code == 0, res_ret.output

    res_eval = runner.invoke(
        app,
        [
            "eval-retrieval",
            "--index-strategy",
            "sentence_window",
            "--no-reranker",
            "--fake-embeddings",
            "--root",
            str(tmp_path),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
