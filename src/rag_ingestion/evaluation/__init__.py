"""Evaluation metrics, benchmark runner, and chart exports."""

from rag_ingestion.evaluation.benchmark import load_eval_dataset, run_benchmark
from rag_ingestion.evaluation.charts import generate_benchmark_charts
from rag_ingestion.evaluation.metrics import (
    compute_hit_at_k,
    compute_ingestion_stats,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    evaluate_vector_store,
    is_chunk_relevant,
    is_mid_sentence_break,
)
from rag_ingestion.evaluation.retrieval_benchmark import (
    evaluate_retriever,
    generate_retrieval_chart,
    run_retrieval_benchmark,
)

__all__ = [
    "compute_hit_at_k",
    "compute_ingestion_stats",
    "compute_mrr",
    "compute_ndcg_at_k",
    "compute_recall_at_k",
    "evaluate_retriever",
    "evaluate_vector_store",
    "generate_benchmark_charts",
    "generate_retrieval_chart",
    "is_chunk_relevant",
    "is_mid_sentence_break",
    "load_eval_dataset",
    "run_benchmark",
    "run_retrieval_benchmark",
]
