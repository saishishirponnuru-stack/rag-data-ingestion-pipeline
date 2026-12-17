"""Embedding abstractions: local sentence-transformers wrapper and deterministic test embedder."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Protocol, runtime_checkable

import numpy as np

from rag_ingestion.config import EmbeddingConfig

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_MODEL_CACHE: dict[str, Any] = {}


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array, guarding against zero-norm rows."""
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (vectors / safe_norms).astype(np.float32)


@runtime_checkable
class BaseEmbedder(Protocol):
    """Protocol for dense text embedders returning float32 numpy arrays."""

    model_name: str
    dimension: int
    normalize_embeddings: bool

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of document/chunk texts into shape (N, dimension)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query text into shape (dimension,)."""
        ...


class FakeEmbedder:
    """Deterministic, zero-network hashed n-gram embedder for fast unit/CI tests.

    Produces reproducible L2-normalized vectors where texts sharing tokens have
    meaningful positive cosine similarity, enabling realistic offline testing of
    FAISS search and semantic similarity breakpoints.
    """

    def __init__(
        self,
        dimension: int = 384,
        normalize_embeddings: bool = True,
        model_name: str = "fake-hash-embedder",
    ) -> None:
        self.dimension = dimension
        self.normalize_embeddings = normalize_embeddings
        self.model_name = model_name

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        features = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        mat = np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)
        return _l2_normalize(mat) if self.normalize_embeddings else mat

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class SentenceTransformerEmbedder:
    """Local HuggingFace sentence-transformers wrapper (default: BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

        if model_name not in _MODEL_CACHE:
            from sentence_transformers import SentenceTransformer

            _MODEL_CACHE[model_name] = SentenceTransformer(model_name)

        self._model = _MODEL_CACHE[model_name]
        dim = (
            self._model.get_embedding_dimension()
            if hasattr(self._model, "get_embedding_dimension")
            else self._model.get_sentence_embedding_dimension()
        )
        self.dimension = int(dim) if dim is not None else 384

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return _l2_normalize(arr) if self.normalize_embeddings else arr

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def create_embedder(config: EmbeddingConfig) -> BaseEmbedder:
    """Instantiate either FakeEmbedder or SentenceTransformerEmbedder from config."""
    if config.use_fake:
        return FakeEmbedder(
            dimension=config.dimension,
            normalize_embeddings=config.normalize_embeddings,
        )
    return SentenceTransformerEmbedder(
        model_name=config.model_name,
        batch_size=config.batch_size,
        normalize_embeddings=config.normalize_embeddings,
    )
