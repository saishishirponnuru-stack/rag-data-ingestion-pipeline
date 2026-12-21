"""Sparse lexical BM25 retriever built over indexed chunks."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag_ingestion.retrieval.base import matches_metadata_filter, validate_top_k
from rag_ingestion.schemas import Chunk, MetadataFilter, RetrievalHit
from rag_ingestion.vectorstore import FAISSVectorStore

logger = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25, preserving snake_case identifiers and their sub-tokens."""
    if not text:
        return []
    tokens: list[str] = []
    for raw_tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw_tok)
        if "_" in raw_tok:
            sub_parts = [p for p in raw_tok.split("_") if p]
            if len(sub_parts) > 1:
                tokens.extend(sub_parts)
    return tokens


class BM25Retriever:
    """Lexical BM25Okapi retriever over Chunk objects with metadata filtering."""

    strategy_name = "bm25"

    def __init__(
        self,
        chunks: list[Chunk],
        parents: dict[str, Chunk] | None = None,
    ) -> None:
        self.chunks: list[Chunk] = [c for c in chunks if not c.is_parent]
        self.parents: dict[str, Chunk] = parents or {}
        self._tokenized_corpus: list[list[str]] = [
            tokenize_for_bm25(c.text) for c in self.chunks
        ]
        self._bm25: BM25Okapi | None = (
            BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
        )

    @classmethod
    def from_store(cls, store: FAISSVectorStore) -> BM25Retriever:
        """Build a BM25Retriever directly from an in-memory FAISSVectorStore."""
        return cls(chunks=store.chunks, parents=store.parents)

    @classmethod
    def from_index_dir(cls, index_dir: Path) -> BM25Retriever:
        """Load persisted chunks/parents from `index_dir` and build a BM25Retriever."""
        store = FAISSVectorStore.load(index_dir)
        return cls.from_store(store)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve top-k lexically matching chunks for `query`."""
        validate_top_k(top_k)
        if not query or not query.strip():
            logger.debug("BM25Retriever received empty query; returning [].")
            return []
        if self._bm25 is None or not self.chunks:
            logger.warning("BM25Retriever called on empty chunk corpus.")
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored_candidates: list[tuple[float, str, Chunk]] = []
        for chunk, raw_score in zip(self.chunks, scores, strict=True):
            score = float(raw_score)
            if score <= 0.0:
                continue
            if not matches_metadata_filter(chunk, filters):
                continue
            scored_candidates.append((score, chunk.metadata.chunk_id, chunk))

        # Deterministic descending score, tie-broken by chunk_id ascending.
        scored_candidates.sort(key=lambda item: (-item[0], item[1]))

        hits: list[RetrievalHit] = []
        for rank_idx, (score, _cid, chunk) in enumerate(scored_candidates[:top_k], start=1):
            parent = (
                self.parents.get(chunk.metadata.parent_id)
                if chunk.metadata.parent_id is not None
                else None
            )
            hits.append(
                RetrievalHit(
                    rank=rank_idx,
                    score=score,
                    chunk=chunk,
                    parent_chunk=parent,
                )
            )
        return hits
