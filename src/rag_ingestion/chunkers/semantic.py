"""Strategy 5: Semantic chunker using consecutive sentence embedding cosine similarity drops."""

from __future__ import annotations

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_ingestion.chunkers.base import BaseChunker, build_chunk, locate_span, split_sentences
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.embeddings.embedder import BaseEmbedder, FakeEmbedder
from rag_ingestion.schemas import Chunk, RawDocument


class SemanticChunker(BaseChunker):
    """Groups consecutive sentences until embedding similarity drops below percentile threshold."""

    strategy_name = "semantic"

    def __init__(
        self,
        config: ChunkingConfig,
        embedder: BaseEmbedder | None = None,
    ) -> None:
        super().__init__(config)
        self.embedder: BaseEmbedder = embedder or FakeEmbedder()
        self._overflow_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.semantic_max_chunk_chars,
            chunk_overlap=config.chunk_overlap,
            separators=["\n", ". ", " ", ""],
        )

    def chunk_document(self, doc: RawDocument) -> list[Chunk]:
        sentences = split_sentences(doc.text)
        if not sentences:
            return []

        if len(sentences) < 3:
            return self._emit_bounded_texts(doc, [" ".join(sentences)], threshold=None)

        embeddings = self.embedder.embed_documents(sentences)
        # Ensure normalized vectors for cosine similarity via dot product.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        normed = embeddings / safe_norms

        similarities = np.sum(normed[:-1] * normed[1:], axis=1)
        threshold = float(np.percentile(similarities, self.config.semantic_percentile_threshold))

        grouped_texts: list[str] = []
        current: list[str] = [sentences[0]]
        current_len = len(sentences[0])

        for idx in range(len(similarities)):
            next_sentence = sentences[idx + 1]
            sim = float(similarities[idx])
            projected_len = current_len + 1 + len(next_sentence)

            should_split = (
                sim < threshold and current_len >= self.config.semantic_min_chunk_chars
            ) or (projected_len > self.config.semantic_max_chunk_chars)

            if should_split and current:
                grouped_texts.append(" ".join(current))
                current = [next_sentence]
                current_len = len(next_sentence)
            else:
                current.append(next_sentence)
                current_len = projected_len

        if current:
            grouped_texts.append(" ".join(current))

        return self._emit_bounded_texts(doc, grouped_texts, threshold=threshold)

    def _emit_bounded_texts(
        self,
        doc: RawDocument,
        grouped_texts: list[str],
        threshold: float | None,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        search_from = 0
        idx = 0

        for group in grouped_texts:
            pieces = (
                [group]
                if len(group) <= self.config.semantic_max_chunk_chars
                else self._overflow_splitter.split_text(group)
            )
            for piece in pieces:
                if not piece.strip():
                    continue
                c_start, c_end = locate_span(
                    doc.text,
                    piece.strip()[:40],
                    search_from=search_from,
                )
                _, tail_end = locate_span(
                    doc.text,
                    piece.strip()[-40:],
                    search_from=c_start,
                )
                c_end = max(c_end, tail_end)

                chunks.append(
                    build_chunk(
                        doc=doc,
                        strategy=self.strategy_name,
                        index=idx,
                        text=piece,
                        char_start=c_start,
                        char_end=c_end,
                        extra={
                            "similarity_threshold": round(threshold, 4)
                            if threshold is not None
                            else None,
                            "embedder": self.embedder.model_name,
                        },
                    )
                )
                search_from = max(0, c_start + 1)
                idx += 1
        return chunks
