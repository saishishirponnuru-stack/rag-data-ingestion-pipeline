"""Reference retrieval helper demonstrating clean Week 2 integration patterns."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

DEFAULT_SIMILARITY_CUTOFF: float = 0.25
MAX_CONTEXT_TOKENS: int = 3072
RECIPROCAL_RANK_CONSTANT_K: int = 60


@dataclass(frozen=True)
class ScoredCandidate:
    """Represents a candidate chunk paired with dense and lexical fusion scores."""

    chunk_id: str
    source_file: str
    text: str
    dense_score: float
    lexical_score: float = 0.0
    fused_score: float = 0.0


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute exact cosine similarity between two 1D vectors safely.

    Returns 0.0 if either vector has near-zero L2 norm to prevent division by zero.
    """
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def reciprocal_rank_fusion(
    ranked_lists: Iterable[list[str]],
    rrf_k: int = RECIPROCAL_RANK_CONSTANT_K,
) -> dict[str, float]:
    """Combine multiple ranked chunk-ID lists using Reciprocal Rank Fusion (RRF).

    Each item at 1-based position r contributes 1 / (rrf_k + r) to its total score.
    Default rrf_k is 60, matching standard Cormack et al. fusion parameters.
    """
    scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank_idx, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank_idx))
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


class ContextBudgetAssembler:
    """Selects top-ranked candidates without exceeding an LLM prompt token budget."""

    def __init__(self, max_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        self.max_tokens = max_tokens

    def select_within_budget(
        self,
        candidates: list[ScoredCandidate],
        token_counts: dict[str, int],
        min_dense_score: float = DEFAULT_SIMILARITY_CUTOFF,
    ) -> list[ScoredCandidate]:
        """Filter weak matches below min_dense_score and pack up to max_tokens."""
        selected: list[ScoredCandidate] = []
        used_tokens = 0
        seen_ids: set[str] = set()

        for cand in candidates:
            if cand.chunk_id in seen_ids:
                continue
            if cand.dense_score < min_dense_score:
                continue
            tokens = token_counts.get(cand.chunk_id, max(1, len(cand.text) // 4))
            if used_tokens + tokens > self.max_tokens:
                continue
            selected.append(cand)
            seen_ids.add(cand.chunk_id)
            used_tokens += tokens
        return selected
