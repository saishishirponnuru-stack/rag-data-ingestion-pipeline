"""Strategy 6: Parent-Child Hierarchical chunker linking small indexed children to larger parents."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_ingestion.chunkers.base import BaseChunker, build_chunk, locate_span
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.schemas import Chunk, RawDocument


class HierarchicalChunker(BaseChunker):
    """Creates larger parent context blocks and smaller child chunks linked via parent_id."""

    strategy_name = "hierarchical"

    def __init__(self, config: ChunkingConfig) -> None:
        super().__init__(config)
        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.hierarchical_parent_size,
            chunk_overlap=config.hierarchical_parent_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.hierarchical_child_size,
            chunk_overlap=config.hierarchical_child_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_document(self, doc: RawDocument) -> list[Chunk]:
        if not doc.text.strip():
            return []

        parent_texts = self._parent_splitter.split_text(doc.text)
        all_chunks: list[Chunk] = []
        parent_search_from = 0
        child_global_idx = 0

        for p_idx, p_text in enumerate(parent_texts):
            if not p_text.strip():
                continue
            p_start, p_end = locate_span(
                doc.text,
                p_text.strip(),
                search_from=parent_search_from,
            )
            parent_chunk = build_chunk(
                doc=doc,
                strategy=self.strategy_name,
                index=p_idx,
                text=p_text,
                char_start=p_start,
                char_end=p_end,
                is_parent=True,
                extra={"role": "parent"},
            )
            all_chunks.append(parent_chunk)

            child_texts = self._child_splitter.split_text(p_text)
            child_search_from = p_start
            for c_text in child_texts:
                if not c_text.strip():
                    continue
                c_start, c_end = locate_span(
                    doc.text,
                    c_text.strip(),
                    search_from=child_search_from,
                )
                child_chunk = build_chunk(
                    doc=doc,
                    strategy=self.strategy_name,
                    index=child_global_idx,
                    text=c_text,
                    char_start=c_start,
                    char_end=c_end,
                    parent_id=parent_chunk.metadata.chunk_id,
                    is_parent=False,
                    extra={"role": "child", "parent_index": p_idx},
                )
                all_chunks.append(child_chunk)
                child_search_from = max(p_start, c_start + 1)
                child_global_idx += 1

            parent_search_from = max(0, p_start + 1)

        return all_chunks
