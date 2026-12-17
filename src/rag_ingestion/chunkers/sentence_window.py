"""Strategy 3: Sentence-Window chunker preserving complete sentences and neighbor windows."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_ingestion.chunkers.base import BaseChunker, build_chunk, locate_span, split_sentences
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.schemas import Chunk, RawDocument


class SentenceWindowChunker(BaseChunker):
    """Packs complete sentences up to target size and stores neighbor context windows."""

    strategy_name = "sentence_window"

    def __init__(self, config: ChunkingConfig) -> None:
        super().__init__(config)
        self._overflow_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=[" ", ""],
        )

    def _normalized_sentences(self, text: str) -> list[str]:
        raw_sentences = split_sentences(text)
        bounded: list[str] = []
        hard_limit = int(self.config.chunk_size * 1.35)
        for sent in raw_sentences:
            if len(sent) > hard_limit:
                bounded.extend(self._overflow_splitter.split_text(sent))
            else:
                bounded.append(sent)
        return [s.strip() for s in bounded if s.strip()]

    def chunk_document(self, doc: RawDocument) -> list[Chunk]:
        sentences = self._normalized_sentences(doc.text)
        if not sentences:
            return []

        groups: list[tuple[int, int]] = []
        i = 0
        n = len(sentences)
        target = self.config.chunk_size
        overlap_budget = self.config.chunk_overlap

        while i < n:
            end_idx = i
            current_len = len(sentences[i])
            while end_idx + 1 < n:
                next_len = len(sentences[end_idx + 1]) + 1
                if current_len + next_len > target:
                    break
                current_len += next_len
                end_idx += 1

            groups.append((i, end_idx))
            if end_idx + 1 >= n:
                break

            # Step forward while retaining trailing sentences within overlap_budget.
            next_start = end_idx + 1
            if overlap_budget > 0 and end_idx > i:
                carried = len(sentences[end_idx])
                candidate = end_idx
                while candidate - 1 > i and carried + 1 + len(sentences[candidate - 1]) <= overlap_budget:
                    candidate -= 1
                    carried += 1 + len(sentences[candidate])
                if carried <= overlap_budget:
                    next_start = candidate
            i = max(i + 1, next_start)

        neighbors = self.config.sentence_window_neighbors
        chunks: list[Chunk] = []
        search_from = 0

        for idx, (start_sent, end_sent) in enumerate(groups):
            chunk_text = " ".join(sentences[start_sent : end_sent + 1])
            before_slice = sentences[max(0, start_sent - neighbors) : start_sent]
            after_slice = sentences[end_sent + 1 : min(n, end_sent + 1 + neighbors)]
            window_before = " ".join(before_slice) if before_slice else None
            window_after = " ".join(after_slice) if after_slice else None

            c_start, c_end = locate_span(
                doc.text,
                sentences[start_sent][:40],
                search_from=search_from,
            )
            _, tail_end = locate_span(
                doc.text,
                sentences[end_sent][-40:],
                search_from=c_start,
            )
            c_end = max(c_end, tail_end)

            chunks.append(
                build_chunk(
                    doc=doc,
                    strategy=self.strategy_name,
                    index=idx,
                    text=chunk_text,
                    char_start=c_start,
                    char_end=c_end,
                    window_before=window_before,
                    window_after=window_after,
                    extra={"sentence_range": [start_sent, end_sent]},
                )
            )
            search_from = max(0, c_start + 1)
        return chunks
