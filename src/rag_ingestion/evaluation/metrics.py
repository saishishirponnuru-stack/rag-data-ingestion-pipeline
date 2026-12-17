"""Ingestion quality metrics and automated retrieval evaluation metrics."""

from __future__ import annotations

import math
import re
import time

import numpy as np

from rag_ingestion.embeddings.embedder import BaseEmbedder
from rag_ingestion.schemas import Chunk, EvalQuestion, StrategyMetrics
from rag_ingestion.vectorstore.faiss_store import FAISSVectorStore

_PROSE_TERMINATORS = (".", "!", "?", ":", ";", "}", "]", ")", "|", "`", '"', "'")
_STRUCTURED_PREFIX_RE = re.compile(
    r"^(?:[-*#>|{\[\"'`]|def\s|class\s|async\s|return\s|from\s|import\s|\d+[\.\)])"
)


def compute_hit_at_k(relevances: list[bool], k: int) -> float:
    """Return 1.0 if any item in the top-k ranked results is relevant, else 0.0."""
    if k <= 0 or not relevances:
        return 0.0
    return 1.0 if any(relevances[:k]) else 0.0


def compute_recall_at_k(relevances: list[bool], total_relevant: int, k: int) -> float:
    """Return fraction of total relevant corpus chunks retrieved within top-k."""
    if k <= 0 or total_relevant <= 0 or not relevances:
        return 0.0
    hits = sum(1 for rel in relevances[:k] if rel)
    return min(hits, total_relevant) / float(total_relevant)


def compute_mrr(relevances: list[bool]) -> float:
    """Compute Reciprocal Rank (1 / rank of first relevant result), or 0.0 if none."""
    for idx, is_rel in enumerate(relevances, start=1):
        if is_rel:
            return 1.0 / float(idx)
    return 0.0


def compute_ndcg_at_k(relevances: list[bool], total_relevant: int, k: int) -> float:
    """Compute binary Normalized Discounted Cumulative Gain at cutoff k."""
    if k <= 0 or total_relevant <= 0 or not relevances:
        return 0.0

    dcg = 0.0
    for idx, is_rel in enumerate(relevances[:k], start=1):
        if is_rel:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(k, total_relevant)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def is_mid_sentence_break(chunk: Chunk) -> bool:
    """Heuristic check for whether a prose chunk starts or ends awkwardly mid-sentence."""
    text = chunk.text.strip()
    if not text:
        return False

    if chunk.metadata.file_type in {"py", "json"}:
        return False

    starts_broken = False
    if not _STRUCTURED_PREFIX_RE.match(text):
        first_alpha = next((ch for ch in text if ch.isalpha()), None)
        if first_alpha is not None and first_alpha.islower():
            starts_broken = True

    ends_broken = not text.endswith(_PROSE_TERMINATORS)
    return starts_broken or ends_broken


def compute_ingestion_stats(chunks: list[Chunk]) -> dict[str, float | int]:
    """Compute chunk size, token distribution, and mid-sentence break statistics."""
    if not chunks:
        return {
            "char_min": 0,
            "char_mean": 0.0,
            "char_median": 0.0,
            "char_p95": 0.0,
            "char_max": 0,
            "token_mean": 0.0,
            "token_max": 0,
            "mid_sentence_break_rate": 0.0,
        }

    char_lens = np.array([c.metadata.char_count for c in chunks], dtype=np.float64)
    token_lens = np.array([c.metadata.token_count for c in chunks], dtype=np.float64)
    breaks = sum(1 for c in chunks if is_mid_sentence_break(c))

    return {
        "char_min": int(np.min(char_lens)),
        "char_mean": round(float(np.mean(char_lens)), 2),
        "char_median": round(float(np.median(char_lens)), 2),
        "char_p95": round(float(np.percentile(char_lens, 95)), 2),
        "char_max": int(np.max(char_lens)),
        "token_mean": round(float(np.mean(token_lens)), 2),
        "token_max": int(np.max(token_lens)),
        "mid_sentence_break_rate": round(breaks / float(len(chunks)), 4),
    }


def is_chunk_relevant(
    source_file: str,
    text: str,
    question: EvalQuestion,
    min_substring_match_ratio: float = 0.5,
) -> bool:
    """Return True if chunk matches expected_source and required factual substrings."""
    if source_file != question.expected_source:
        return False
    if not question.expected_substrings:
        return True

    lowered = text.lower()
    matches = sum(1 for sub in question.expected_substrings if sub.lower() in lowered)
    required = max(1, math.ceil(len(question.expected_substrings) * min_substring_match_ratio))
    return matches >= required


def evaluate_vector_store(
    *,
    store: FAISSVectorStore,
    embedder: BaseEmbedder,
    questions: list[EvalQuestion],
    ingestion_time_sec: float,
    index_size_kb: float,
    top_k: int = 5,
    min_substring_match_ratio: float = 0.5,
    resolve_parents: bool = False,
    eval_mode: str = "standard",
) -> StrategyMetrics:
    """Evaluate both ingestion quality and retrieval metrics for a FAISSVectorStore."""
    stats = compute_ingestion_stats(store.chunks)

    hit1_scores: list[float] = []
    hit3_scores: list[float] = []
    hit5_scores: list[float] = []
    recall5_scores: list[float] = []
    mrr_scores: list[float] = []
    ndcg5_scores: list[float] = []
    latencies_ms: list[float] = []

    parent_hits_total = 0
    parent_hits_resolved = 0

    for q in questions:
        # Count total relevant units in this index under the same evaluation mode.
        if resolve_parents and store.parents:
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
            # Search deeper over child chunks so parent deduplication still yields up to top_k unique parents.
            candidate_k = min(len(store.chunks), max(top_k * 4, top_k))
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
            candidate_k = top_k

        t0 = time.perf_counter()
        hits = store.search(q.question, embedder=embedder, top_k=candidate_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        relevances: list[bool] = []
        seen_parent_ids: set[str] = set()
        for hit in hits:
            if hit.chunk.metadata.parent_id is not None:
                parent_hits_total += 1
                if hit.parent_chunk is not None:
                    parent_hits_resolved += 1

            if resolve_parents and hit.parent_chunk is not None:
                pid = hit.parent_chunk.metadata.chunk_id
                if pid in seen_parent_ids:
                    continue
                seen_parent_ids.add(pid)
                eval_text = hit.parent_chunk.text
                eval_source = hit.parent_chunk.metadata.source_file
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
            if len(relevances) >= top_k:
                break

        hit1_scores.append(compute_hit_at_k(relevances, 1))
        hit3_scores.append(compute_hit_at_k(relevances, 3))
        hit5_scores.append(compute_hit_at_k(relevances, 5))
        recall5_scores.append(compute_recall_at_k(relevances, total_rel, 5))
        mrr_scores.append(compute_mrr(relevances))
        ndcg5_scores.append(compute_ndcg_at_k(relevances, total_rel, 5))

    parent_res_rate = (
        round(parent_hits_resolved / float(parent_hits_total), 4)
        if parent_hits_total > 0
        else None
    )

    return StrategyMetrics(
        strategy=store.manifest.strategy,
        eval_mode=eval_mode,
        chunk_count=store.manifest.chunk_count,
        parent_count=store.manifest.parent_count,
        duplicates_removed=store.manifest.duplicates_removed,
        char_min=int(stats["char_min"]),
        char_mean=float(stats["char_mean"]),
        char_median=float(stats["char_median"]),
        char_p95=float(stats["char_p95"]),
        char_max=int(stats["char_max"]),
        token_mean=float(stats["token_mean"]),
        token_max=int(stats["token_max"]),
        mid_sentence_break_rate=float(stats["mid_sentence_break_rate"]),
        ingestion_time_sec=round(ingestion_time_sec, 4),
        index_size_kb=round(index_size_kb, 2),
        hit_at_1=round(float(np.mean(hit1_scores)), 4),
        hit_at_3=round(float(np.mean(hit3_scores)), 4),
        hit_at_5=round(float(np.mean(hit5_scores)), 4),
        recall_at_5=round(float(np.mean(recall5_scores)), 4),
        mrr=round(float(np.mean(mrr_scores)), 4),
        ndcg_at_5=round(float(np.mean(ndcg5_scores)), 4),
        mean_query_latency_ms=round(float(np.mean(latencies_ms)), 3),
        parent_resolution_rate=parent_res_rate,
    )
