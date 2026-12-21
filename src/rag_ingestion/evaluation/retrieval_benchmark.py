"""Week 2 retrieval pipeline evaluation, comparative reports, and visualization."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rag_ingestion.config import EmbeddingConfig, IngestionConfig, RetrievalConfig
from rag_ingestion.embeddings import BaseEmbedder, create_embedder
from rag_ingestion.evaluation.benchmark import load_eval_dataset
from rag_ingestion.evaluation.metrics import (
    compute_hit_at_k,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    is_chunk_relevant,
)
from rag_ingestion.retrieval import (
    BaseReranker,
    BaseRetriever,
    BM25Retriever,
    ContextResolver,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    MMRRetriever,
    RerankRetriever,
)
from rag_ingestion.schemas import EvalQuestion, RetrievalBenchmarkResult
from rag_ingestion.vectorstore import FAISSVectorStore

_CHART_PALETTE = ["#2563EB", "#0D9488", "#D97706", "#7C3AED", "#DC2626"]


def evaluate_retriever(
    *,
    retriever: BaseRetriever,
    retrieval_strategy: str,
    store: FAISSVectorStore,
    questions: list[EvalQuestion],
    top_k: int = 5,
    min_substring_match_ratio: float = 0.5,
    resolve_parents: bool = False,
    expand_sentence_window: bool = False,
) -> RetrievalBenchmarkResult:
    """Evaluate any BaseRetriever on `questions` and return RetrievalBenchmarkResult."""
    if not questions:
        raise ValueError("Evaluation question list must not be empty.")

    resolver = ContextResolver(parents=store.parents)
    use_parent_mode = resolve_parents and bool(store.parents)

    hit1_scores: list[float] = []
    hit3_scores: list[float] = []
    hit5_scores: list[float] = []
    recall5_scores: list[float] = []
    mrr_scores: list[float] = []
    ndcg5_scores: list[float] = []
    latencies_ms: list[float] = []

    for q in questions:
        if use_parent_mode:
            total_rel = sum(
                1
                for parent in store.parents.values()
                if is_chunk_relevant(
                    parent.metadata.source_file,
                    parent.text,
                    q,
                    min_substring_match_ratio=min_substring_match_ratio,
                )
            )
            fetch_k = min(len(store.chunks), max(top_k * 4, top_k))
        else:
            total_rel = sum(
                1
                for ch in store.chunks
                if is_chunk_relevant(
                    ch.metadata.source_file,
                    ch.text,
                    q,
                    min_substring_match_ratio=min_substring_match_ratio,
                )
            )
            fetch_k = top_k

        t0 = time.perf_counter()
        raw_hits = retriever.retrieve(q.question, top_k=fetch_k)
        hits = resolver.resolve_hits(
            raw_hits,
            resolve_parents=use_parent_mode,
            expand_sentence_window=expand_sentence_window,
            deduplicate_parents=use_parent_mode,
        )[:top_k]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        relevances: list[bool] = []
        for hit in hits:
            if use_parent_mode and hit.parent_chunk is not None:
                eval_text = hit.parent_chunk.text
                eval_source = hit.parent_chunk.metadata.source_file
            elif expand_sentence_window and "expanded_text" in hit.chunk.metadata.extra:
                eval_text = str(hit.chunk.metadata.extra["expanded_text"])
                eval_source = hit.chunk.metadata.source_file
            else:
                eval_text = hit.chunk.text
                eval_source = hit.chunk.metadata.source_file

            relevances.append(
                is_chunk_relevant(
                    eval_source,
                    eval_text,
                    q,
                    min_substring_match_ratio=min_substring_match_ratio,
                )
            )

        hit1_scores.append(compute_hit_at_k(relevances, 1))
        hit3_scores.append(compute_hit_at_k(relevances, 3))
        hit5_scores.append(compute_hit_at_k(relevances, 5))
        recall5_scores.append(compute_recall_at_k(relevances, total_rel, 5))
        mrr_scores.append(compute_mrr(relevances))
        ndcg5_scores.append(compute_ndcg_at_k(relevances, total_rel, 5))

    return RetrievalBenchmarkResult(
        retrieval_strategy=retrieval_strategy,
        index_strategy=store.manifest.strategy,
        hit_at_1=round(float(np.mean(hit1_scores)), 4),
        hit_at_3=round(float(np.mean(hit3_scores)), 4),
        hit_at_5=round(float(np.mean(hit5_scores)), 4),
        recall_at_5=round(float(np.mean(recall5_scores)), 4),
        mrr=round(float(np.mean(mrr_scores)), 4),
        ndcg_at_5=round(float(np.mean(ndcg5_scores)), 4),
        mean_query_latency_ms=round(float(np.mean(latencies_ms)), 3),
        num_queries=len(questions),
    )


def generate_retrieval_chart(
    results: list[RetrievalBenchmarkResult],
    charts_dir: Path,
) -> Path:
    """Render a grouped bar chart comparing retrieval pipelines."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=200)
    labels = [r.retrieval_strategy.replace("_", "\n") for r in results]
    x = np.arange(len(labels))
    specs = [
        ("Hit@1", [r.hit_at_1 for r in results], _CHART_PALETTE[0]),
        ("Hit@3", [r.hit_at_3 for r in results], _CHART_PALETTE[1]),
        ("Hit@5", [r.hit_at_5 for r in results], _CHART_PALETTE[2]),
        ("MRR", [r.mrr for r in results], _CHART_PALETTE[3]),
        ("NDCG@5", [r.ndcg_at_5 for r in results], _CHART_PALETTE[4]),
    ]
    width = 0.15
    for i, (name, vals, color) in enumerate(specs):
        offset = (i - 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=name, color=color, alpha=0.92)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (0.0 - 1.0)")
    index_name = results[0].index_strategy if results else "index"
    ax.set_title(
        f"Week 2 Retrieval Pipelines Comparison (index={index_name}, {results[0].num_queries} Queries)"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False)
    fig.tight_layout()

    out_path = charts_dir / "retrieval_pipeline_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _render_retrieval_markdown(
    results: list[RetrievalBenchmarkResult],
    index_strategy: str,
    embedding_model: str,
) -> str:
    best_mrr = max(results, key=lambda r: (r.mrr, r.ndcg_at_5)).retrieval_strategy
    best_ndcg = max(results, key=lambda r: (r.ndcg_at_5, r.mrr)).retrieval_strategy
    lines = [
        "# Week 2 Retrieval Pipeline Benchmark Report",
        "",
        f"- **Index Strategy:** `{index_strategy}`",
        f"- **Embedding Model:** `{embedding_model}`",
        f"- **Golden Queries:** {results[0].num_queries if results else 0}",
        f"- **Best Retrieval Strategy (MRR):** `{best_mrr}`",
        f"- **Best Retrieval Strategy (NDCG@5):** `{best_ndcg}`",
        "",
        "| Retrieval Strategy | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.retrieval_strategy}` | {r.hit_at_1:.3f} | {r.hit_at_3:.3f} | "
            f"{r.hit_at_5:.3f} | {r.recall_at_5:.3f} | {r.mrr:.3f} | {r.ndcg_at_5:.3f} | "
            f"{r.mean_query_latency_ms:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_retrieval_benchmark(
    *,
    ingestion_config: IngestionConfig | None = None,
    retrieval_config: RetrievalConfig | None = None,
    index_strategy: str = "sentence_window",
    embedder: BaseEmbedder | None = None,
    reranker: BaseReranker | None = None,
    include_reranker: bool = True,
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    render_chart: bool = True,
) -> list[RetrievalBenchmarkResult]:
    """Benchmark dense, BM25, hybrid (RRF & weighted), MMR, and cross-encoder reranking."""
    cfg = ingestion_config or IngestionConfig()
    rcfg = retrieval_config or RetrievalConfig()
    index_dir = cfg.resolved_indexes_dir() / index_strategy
    store = FAISSVectorStore.load(index_dir)

    active_embedder = embedder
    if active_embedder is None:
        use_fake = cfg.embedding.use_fake or (
            store.manifest.embedding_model == "fake-hash-embedder"
        )
        active_embedder = create_embedder(
            EmbeddingConfig(
                model_name=store.manifest.embedding_model,
                dimension=store.manifest.embedding_dimension,
                normalize_embeddings=store.manifest.normalize_embeddings,
                use_fake=use_fake,
            )
        )

    questions = load_eval_dataset(cfg.resolved_eval_dataset_path())
    dense = DenseRetriever(store=store, embedder=active_embedder)
    bm25 = BM25Retriever.from_store(store)
    hybrid_rrf = HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        fusion_method="rrf",
        alpha=rcfg.alpha,
        candidate_k=rcfg.candidate_k,
    )
    hybrid_weighted = HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        fusion_method="weighted",
        alpha=rcfg.alpha,
        candidate_k=rcfg.candidate_k,
    )
    mmr = MMRRetriever(
        base_retriever=dense,
        embedder=active_embedder,
        candidate_k=rcfg.candidate_k,
        mmr_lambda=rcfg.mmr_lambda,
        vector_provider=dense.reconstruct_vectors,
    )

    pipelines: list[tuple[str, BaseRetriever]] = [
        ("dense", dense),
        ("bm25", bm25),
        ("hybrid_rrf", hybrid_rrf),
        ("hybrid_weighted", hybrid_weighted),
        ("mmr", mmr),
    ]

    if include_reranker:
        active_reranker = reranker or CrossEncoderReranker(model_name=reranker_model)
        pipelines.append(
            (
                "hybrid_rerank",
                RerankRetriever(
                    base_retriever=hybrid_rrf,
                    reranker=active_reranker,
                    candidate_k=rcfg.candidate_k,
                ),
            )
        )

    results: list[RetrievalBenchmarkResult] = []
    for name, retriever in pipelines:
        results.append(
            evaluate_retriever(
                retriever=retriever,
                retrieval_strategy=name,
                store=store,
                questions=questions,
                top_k=rcfg.top_k,
                resolve_parents=rcfg.resolve_parents,
                expand_sentence_window=rcfg.expand_sentence_window,
            )
        )

    reports_dir = cfg.resolved_reports_dir()
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "retrieval_results.json").write_text(
        json.dumps([r.model_dump() for r in results], indent=2),
        encoding="utf-8",
    )
    pd.DataFrame([r.model_dump() for r in results]).to_csv(
        reports_dir / "retrieval_results.csv",
        index=False,
        encoding="utf-8",
    )
    (reports_dir / "retrieval_report.md").write_text(
        _render_retrieval_markdown(results, index_strategy, store.manifest.embedding_model),
        encoding="utf-8",
    )

    if render_chart and results:
        generate_retrieval_chart(results, cfg.resolved_charts_dir())

    return results
