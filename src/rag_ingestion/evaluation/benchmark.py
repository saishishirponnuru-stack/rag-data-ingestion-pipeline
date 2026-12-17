"""Multi-strategy benchmark and recursive chunk-size/overlap ablation runner."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rag_ingestion.config import BenchmarkConfig, ChunkingConfig, IngestionConfig
from rag_ingestion.embeddings import BaseEmbedder, create_embedder
from rag_ingestion.evaluation.charts import generate_benchmark_charts
from rag_ingestion.evaluation.metrics import evaluate_vector_store
from rag_ingestion.pipeline import IngestionPipeline
from rag_ingestion.schemas import (
    AblationResult,
    BenchmarkSummary,
    EvalQuestion,
    StrategyMetrics,
)
from rag_ingestion.vectorstore import FAISSVectorStore


def load_eval_dataset(path: Path) -> list[EvalQuestion]:
    """Load golden evaluation questions from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalQuestion.model_validate(item) for item in raw]


def _render_markdown_report(summary: BenchmarkSummary) -> str:
    lines = [
        "# Week 1 RAG Data Ingestion Benchmark Report",
        "",
        f"- **Generated (UTC):** {summary.generated_at_utc}",
        f"- **Embedding Model:** `{summary.embedding_model}`",
        f"- **Golden Eval Queries:** {summary.eval_question_count}",
        f"- **Relevance Rule:** `source_file == expected_source` AND `>= {int(summary.min_substring_match_ratio * 100)}%` of `expected_substrings` matched",
        f"- **Best Strategy (MRR):** `{summary.best_strategy_by_mrr}`",
        f"- **Best Strategy (NDCG@5):** `{summary.best_strategy_by_ndcg5}`",
        "",
        "## Strategy Comparison",
        "",
        "| Strategy | Mode | Chunks | Mean Chars | Break Rate | Ingest (s) | Index (KB) | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in summary.strategies:
        lines.append(
            f"| `{m.strategy}` | {m.eval_mode} | {m.chunk_count} | {m.char_mean:.1f} | "
            f"{m.mid_sentence_break_rate * 100:.1f}% | {m.ingestion_time_sec:.3f} | {m.index_size_kb:.1f} | "
            f"{m.hit_at_1:.3f} | {m.hit_at_3:.3f} | {m.hit_at_5:.3f} | {m.recall_at_5:.3f} | "
            f"{m.mrr:.3f} | {m.ndcg_at_5:.3f} | {m.mean_query_latency_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Recursive Chunk-Size & Overlap Ablation",
            "",
            "| Chunk Size | Overlap | Chunks | Mean Chars | Break Rate | Ingest (s) | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in summary.ablation:
        lines.append(
            f"| {r.chunk_size} | {r.chunk_overlap} | {r.chunk_count} | {r.char_mean:.1f} | "
            f"{r.mid_sentence_break_rate * 100:.1f}% | {r.ingestion_time_sec:.3f} | "
            f"{r.hit_at_1:.3f} | {r.hit_at_3:.3f} | {r.hit_at_5:.3f} | {r.recall_at_5:.3f} | "
            f"{r.mrr:.3f} | {r.ndcg_at_5:.3f} | {r.mean_query_latency_ms:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    ingestion_config: IngestionConfig | None = None,
    benchmark_config: BenchmarkConfig | None = None,
    embedder: BaseEmbedder | None = None,
    rebuild_indexes: bool = True,
    render_charts: bool = True,
) -> BenchmarkSummary:
    """Evaluate all 6 chunking strategies + recursive ablation and persist reports/charts."""
    cfg = ingestion_config or IngestionConfig()
    bcfg = benchmark_config or BenchmarkConfig()
    active_embedder = embedder or create_embedder(cfg.embedding)

    questions = load_eval_dataset(cfg.resolved_eval_dataset_path())
    pipeline = IngestionPipeline(config=cfg, embedder=active_embedder)
    docs = pipeline.load_documents()

    strategy_metrics: list[StrategyMetrics] = []
    for strategy in bcfg.strategies:
        index_dir = cfg.resolved_indexes_dir() / strategy
        if rebuild_indexes or not (index_dir / "manifest.json").exists():
            store, ingest_sec, _dups = pipeline.ingest_strategy(
                strategy,
                docs=docs,
                save=True,
                index_dir=index_dir,
            )
            size_kb = FAISSVectorStore.directory_size_kb(index_dir)
        else:
            store = FAISSVectorStore.load(index_dir)
            ingest_sec = 0.0
            size_kb = FAISSVectorStore.directory_size_kb(index_dir)

        if strategy == "hierarchical":
            strategy_metrics.append(
                evaluate_vector_store(
                    store=store,
                    embedder=active_embedder,
                    questions=questions,
                    ingestion_time_sec=ingest_sec,
                    index_size_kb=size_kb,
                    top_k=bcfg.top_k,
                    min_substring_match_ratio=bcfg.min_substring_match_ratio,
                    resolve_parents=True,
                    eval_mode="parent_resolved",
                )
            )
            strategy_metrics.append(
                evaluate_vector_store(
                    store=store,
                    embedder=active_embedder,
                    questions=questions,
                    ingestion_time_sec=ingest_sec,
                    index_size_kb=size_kb,
                    top_k=bcfg.top_k,
                    min_substring_match_ratio=bcfg.min_substring_match_ratio,
                    resolve_parents=False,
                    eval_mode="child_only",
                )
            )
        else:
            strategy_metrics.append(
                evaluate_vector_store(
                    store=store,
                    embedder=active_embedder,
                    questions=questions,
                    ingestion_time_sec=ingest_sec,
                    index_size_kb=size_kb,
                    top_k=bcfg.top_k,
                    min_substring_match_ratio=bcfg.min_substring_match_ratio,
                    resolve_parents=False,
                    eval_mode="standard",
                )
            )

    ablation_results: list[AblationResult] = []
    for chunk_size, chunk_overlap in bcfg.ablation_configs:
        ab_cfg = cfg.model_copy(
            update={
                "chunking": ChunkingConfig(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            }
        )
        ab_pipeline = IngestionPipeline(config=ab_cfg, embedder=active_embedder)
        ab_store, ab_ingest_sec, _ = ab_pipeline.ingest_strategy(
            "recursive",
            docs=docs,
            save=False,
        )
        ab_metrics = evaluate_vector_store(
            store=ab_store,
            embedder=active_embedder,
            questions=questions,
            ingestion_time_sec=ab_ingest_sec,
            index_size_kb=0.0,
            top_k=bcfg.top_k,
            min_substring_match_ratio=bcfg.min_substring_match_ratio,
            resolve_parents=False,
            eval_mode="ablation",
        )
        ablation_results.append(
            AblationResult(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunk_count=ab_metrics.chunk_count,
                char_mean=ab_metrics.char_mean,
                mid_sentence_break_rate=ab_metrics.mid_sentence_break_rate,
                ingestion_time_sec=ab_metrics.ingestion_time_sec,
                hit_at_1=ab_metrics.hit_at_1,
                hit_at_3=ab_metrics.hit_at_3,
                hit_at_5=ab_metrics.hit_at_5,
                recall_at_5=ab_metrics.recall_at_5,
                mrr=ab_metrics.mrr,
                ndcg_at_5=ab_metrics.ndcg_at_5,
                mean_query_latency_ms=ab_metrics.mean_query_latency_ms,
            )
        )

    primary_rows = [
        m
        for m in strategy_metrics
        if not (m.strategy == "hierarchical" and m.eval_mode == "child_only")
    ]
    best_mrr = max(primary_rows, key=lambda m: (m.mrr, m.ndcg_at_5, m.hit_at_5)).strategy
    best_ndcg5 = max(primary_rows, key=lambda m: (m.ndcg_at_5, m.mrr, m.hit_at_5)).strategy

    summary = BenchmarkSummary(
        embedding_model=active_embedder.model_name,
        eval_question_count=len(questions),
        min_substring_match_ratio=bcfg.min_substring_match_ratio,
        strategies=strategy_metrics,
        ablation=ablation_results,
        best_strategy_by_mrr=best_mrr,
        best_strategy_by_ndcg5=best_ndcg5,
    )

    reports_dir = cfg.resolved_reports_dir()
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "results.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    pd.DataFrame([m.model_dump() for m in strategy_metrics]).to_csv(
        reports_dir / "results.csv",
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame([r.model_dump() for r in ablation_results]).to_csv(
        reports_dir / "ablation.csv",
        index=False,
        encoding="utf-8",
    )
    (reports_dir / "benchmark_report.md").write_text(
        _render_markdown_report(summary),
        encoding="utf-8",
    )

    if render_charts:
        generate_benchmark_charts(
            strategy_metrics=strategy_metrics,
            ablation_results=ablation_results,
            charts_dir=cfg.resolved_charts_dir(),
        )

    return summary
