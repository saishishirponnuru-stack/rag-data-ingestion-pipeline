"""Strategy 2: Recursive Character chunker with hierarchical separators and overlap."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_ingestion.chunkers.base import BaseChunker, build_chunk, locate_span
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.schemas import Chunk, RawDocument


class RecursiveChunker(BaseChunker):
    """Splits text recursively using paragraph, line, sentence, and word boundaries."""

    strategy_name = "recursive"

    def __init__(self, config: ChunkingConfig) -> None:
        super().__init__(config)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def chunk_document(self, doc: RawDocument) -> list[Chunk]:
        if not doc.text.strip():
            return []

        raw_pieces = self._splitter.split_text(doc.text)
        chunks: list[Chunk] = []
        search_from = 0

        for idx, piece in enumerate(raw_pieces):
            if not piece.strip():
                continue
            c_start, c_end = locate_span(doc.text, piece.strip(), search_from=search_from)
            chunks.append(
                build_chunk(
                    doc=doc,
                    strategy=self.strategy_name,
                    index=idx,
                    text=piece,
                    char_start=c_start,
                    char_end=c_end,
                )
            )
            search_from = max(0, c_start + 1)
        return chunks
