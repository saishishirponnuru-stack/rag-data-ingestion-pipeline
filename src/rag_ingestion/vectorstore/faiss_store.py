"""FAISS IndexFlatIP vector store with JSONL chunk/parent metadata and manifest persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import faiss
import numpy as np

from rag_ingestion.embeddings.embedder import BaseEmbedder
from rag_ingestion.schemas import Chunk, IndexManifest, RetrievalHit


class FAISSVectorStore:
    """Local FAISS vector store using inner-product similarity over normalized embeddings."""

    def __init__(
        self,
        index: faiss.IndexFlatIP,
        chunks: list[Chunk],
        parents: dict[str, Chunk],
        manifest: IndexManifest,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.parents = parents
        self.manifest = manifest

    @classmethod
    def from_chunks(
        cls,
        chunks: list[Chunk],
        embedder: BaseEmbedder,
        strategy: str,
        duplicates_removed: int = 0,
        chunking_params: dict[str, Any] | None = None,
    ) -> FAISSVectorStore:
        """Build an in-memory FAISSVectorStore from chunks and an embedder."""
        indexed_chunks = [c for c in chunks if not c.is_parent]
        parent_map = {c.metadata.chunk_id: c for c in chunks if c.is_parent}

        index = faiss.IndexFlatIP(embedder.dimension)
        if indexed_chunks:
            texts = [c.text for c in indexed_chunks]
            vectors = np.ascontiguousarray(embedder.embed_documents(texts), dtype=np.float32)
            index.add(vectors)

        manifest = IndexManifest(
            strategy=strategy,
            embedding_model=embedder.model_name,
            embedding_dimension=embedder.dimension,
            normalize_embeddings=embedder.normalize_embeddings,
            chunk_count=len(indexed_chunks),
            parent_count=len(parent_map),
            duplicates_removed=duplicates_removed,
            chunking_params=chunking_params or {},
        )
        return cls(index=index, chunks=indexed_chunks, parents=parent_map, manifest=manifest)

    def search_vector(self, query_vector: np.ndarray, top_k: int = 5) -> list[RetrievalHit]:
        """Search the FAISS index with a pre-computed query vector."""
        if not self.chunks or self.index.ntotal == 0 or top_k <= 0:
            return []

        k = min(top_k, len(self.chunks))
        q = np.ascontiguousarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        scores, indices = self.index.search(q, k)
        hits: list[RetrievalHit] = []
        for rank_idx, (score, doc_idx) in enumerate(
            zip(scores[0], indices[0], strict=True),
            start=1,
        ):
            if doc_idx < 0 or doc_idx >= len(self.chunks):
                continue
            chunk = self.chunks[int(doc_idx)]
            parent = (
                self.parents.get(chunk.metadata.parent_id)
                if chunk.metadata.parent_id is not None
                else None
            )
            hits.append(
                RetrievalHit(
                    rank=rank_idx,
                    score=float(score),
                    chunk=chunk,
                    parent_chunk=parent,
                )
            )
        return hits

    def search(self, query: str, embedder: BaseEmbedder, top_k: int = 5) -> list[RetrievalHit]:
        """Embed `query` and return top-k ranked RetrievalHit items."""
        q_vec = embedder.embed_query(query)
        return self.search_vector(q_vec, top_k=top_k)

    def save(self, directory: Path) -> float:
        """Persist index.faiss, chunks.jsonl, parents.jsonl, and manifest.json."""
        directory.mkdir(parents=True, exist_ok=True)
        index_path = directory / "index.faiss"
        chunks_path = directory / "chunks.jsonl"
        parents_path = directory / "parents.jsonl"
        manifest_path = directory / "manifest.json"

        faiss.write_index(self.index, str(index_path))

        chunks_lines = [chunk.model_dump_json() for chunk in self.chunks]
        chunks_path.write_text(
            "\n".join(chunks_lines) + ("\n" if chunks_lines else ""),
            encoding="utf-8",
        )

        parent_lines = [parent.model_dump_json() for parent in self.parents.values()]
        parents_path.write_text(
            "\n".join(parent_lines) + ("\n" if parent_lines else ""),
            encoding="utf-8",
        )

        manifest_path.write_text(self.manifest.model_dump_json(indent=2), encoding="utf-8")
        return self.directory_size_kb(directory)

    @staticmethod
    def directory_size_kb(directory: Path) -> float:
        """Compute total persisted artifact size in kilobytes."""
        total_bytes = 0
        for filename in ("index.faiss", "chunks.jsonl", "parents.jsonl", "manifest.json"):
            file_path = directory / filename
            if file_path.exists():
                total_bytes += file_path.stat().st_size
        return round(total_bytes / 1024.0, 2)

    @classmethod
    def load(cls, directory: Path) -> FAISSVectorStore:
        """Load a persisted FAISSVectorStore from `directory`."""
        manifest_path = directory / "manifest.json"
        index_path = directory / "index.faiss"
        chunks_path = directory / "chunks.jsonl"
        parents_path = directory / "parents.jsonl"

        if not manifest_path.exists() or not index_path.exists():
            raise FileNotFoundError(f"Missing FAISS store artifacts in: {directory}")

        manifest = IndexManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(index_path))

        chunks: list[Chunk] = []
        if chunks_path.exists():
            for line in chunks_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    chunks.append(Chunk.model_validate_json(line))

        parents: dict[str, Chunk] = {}
        if parents_path.exists():
            for line in parents_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    parent = Chunk.model_validate_json(line)
                    parents[parent.metadata.chunk_id] = parent

        return cls(index=index, chunks=chunks, parents=parents, manifest=manifest)
