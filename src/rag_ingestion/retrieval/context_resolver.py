"""Post-retrieval context expansion: hierarchical parent resolution & sentence windows."""

from __future__ import annotations

from rag_ingestion.schemas import Chunk, RetrievalHit


def expand_sentence_window_text(chunk: Chunk) -> str:
    """Combine window_before, chunk.text, and window_after without duplicating adjacent sentences."""
    parts: list[str] = []
    before = (chunk.metadata.window_before or "").strip()
    core = chunk.text.strip()
    after = (chunk.metadata.window_after or "").strip()

    if before and before not in core:
        parts.append(before)
    if core:
        parts.append(core)
    if after and after not in core:
        parts.append(after)
    return " ".join(parts)


class ContextResolver:
    """Applies configurable parent-child resolution and sentence-window expansion."""

    def __init__(self, parents: dict[str, Chunk] | None = None) -> None:
        self.parents: dict[str, Chunk] = parents or {}

    def resolve_hits(
        self,
        hits: list[RetrievalHit],
        *,
        resolve_parents: bool = True,
        expand_sentence_window: bool = False,
        deduplicate_parents: bool = True,
    ) -> list[RetrievalHit]:
        """Enrich hits with parent blocks and/or sentence-window text without mutating inputs."""
        if not hits:
            return []

        resolved: list[RetrievalHit] = []
        seen_parent_ids: set[str] = set()
        seen_chunk_ids: set[str] = set()

        for hit in hits:
            cid = hit.chunk.metadata.chunk_id
            if cid in seen_chunk_ids:
                continue
            seen_chunk_ids.add(cid)

            parent_chunk = hit.parent_chunk
            if resolve_parents and parent_chunk is None and hit.chunk.metadata.parent_id:
                parent_chunk = self.parents.get(hit.chunk.metadata.parent_id)

            if resolve_parents and deduplicate_parents and parent_chunk is not None:
                pid = parent_chunk.metadata.chunk_id
                if pid in seen_parent_ids:
                    continue
                seen_parent_ids.add(pid)

            chunk_copy = hit.chunk
            if expand_sentence_window:
                expanded = expand_sentence_window_text(hit.chunk)
                extra = dict(hit.chunk.metadata.extra)
                extra["expanded_text"] = expanded
                meta_copy = hit.chunk.metadata.model_copy(update={"extra": extra})
                chunk_copy = hit.chunk.model_copy(update={"metadata": meta_copy})

            resolved.append(
                RetrievalHit(
                    rank=len(resolved) + 1,
                    score=hit.score,
                    chunk=chunk_copy,
                    parent_chunk=parent_chunk if resolve_parents else None,
                )
            )
        return resolved
