"""Strategy 1: Fixed-Size chunker supporting both character and token modes."""

from __future__ import annotations

from rag_ingestion.chunkers.base import BaseChunker, build_chunk, get_token_encoding, locate_span
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.schemas import Chunk, RawDocument


class FixedSizeChunker(BaseChunker):
    """Splits text into uniform slices by character count or BPE token count."""

    strategy_name = "fixed_size"

    def __init__(self, config: ChunkingConfig) -> None:
        super().__init__(config)
        if self.config.fixed_mode == "char" and self.config.chunk_overlap >= self.config.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
        if (
            self.config.fixed_mode == "token"
            and self.config.token_chunk_overlap >= self.config.token_chunk_size
        ):
            raise ValueError("token_chunk_overlap must be strictly smaller than token_chunk_size.")

    def chunk_document(self, doc: RawDocument) -> list[Chunk]:
        text = doc.text
        if not text.strip():
            return []

        if self.config.fixed_mode == "token":
            return self._chunk_by_tokens(doc)
        return self._chunk_by_chars(doc)

    def _chunk_by_chars(self, doc: RawDocument) -> list[Chunk]:
        text = doc.text
        size = self.config.chunk_size
        step = max(1, size - self.config.chunk_overlap)
        chunks: list[Chunk] = []

        start = 0
        idx = 0
        n = len(text)
        while start < n:
            end = min(n, start + size)
            piece = text[start:end]
            if piece.strip():
                chunks.append(
                    build_chunk(
                        doc=doc,
                        strategy=self.strategy_name,
                        index=idx,
                        text=piece,
                        char_start=start,
                        char_end=end,
                        extra={"mode": "char", "target_size": size},
                    )
                )
                idx += 1
            if end >= n:
                break
            start += step
        return chunks

    def _chunk_by_tokens(self, doc: RawDocument) -> list[Chunk]:
        encoding = get_token_encoding()
        tokens = encoding.encode(doc.text)
        if not tokens:
            return []

        size = self.config.token_chunk_size
        step = max(1, size - self.config.token_chunk_overlap)
        chunks: list[Chunk] = []

        start_tok = 0
        search_from = 0
        idx = 0
        n_toks = len(tokens)

        while start_tok < n_toks:
            end_tok = min(n_toks, start_tok + size)
            piece = encoding.decode(tokens[start_tok:end_tok])
            # Re-encoding stripped text can occasionally add 1 BPE token at boundaries.
            while end_tok > start_tok + 1 and len(encoding.encode(piece.strip())) > size:
                end_tok -= 1
                piece = encoding.decode(tokens[start_tok:end_tok])
            if piece.strip():
                c_start, c_end = locate_span(doc.text, piece.strip(), search_from=search_from)
                chunks.append(
                    build_chunk(
                        doc=doc,
                        strategy=self.strategy_name,
                        index=idx,
                        text=piece,
                        char_start=c_start,
                        char_end=c_end,
                        extra={"mode": "token", "target_tokens": size},
                    )
                )
                search_from = max(0, c_start)
                idx += 1
            if end_tok >= n_toks:
                break
            start_tok += step
        return chunks
