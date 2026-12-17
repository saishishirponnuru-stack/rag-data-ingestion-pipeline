"""Shared chunker base classes, deterministic IDs, SHA-256 deduplication, and registry."""

from __future__ import annotations

import hashlib
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import tiktoken

from rag_ingestion.config import ChunkingConfig
from rag_ingestion.embeddings.embedder import BaseEmbedder
from rag_ingestion.schemas import Chunk, ChunkMetadata, RawDocument

_ENCODING: tiktoken.Encoding | None = None
_WHITESPACE_RE = re.compile(r"\s+")
_ABBREV_GUARD_RE = re.compile(
    r"\b(?:e\.g|i\.e|etc|vs|Dr|Mr|Ms|Mrs|Prof|Inc|Ltd|Fig|No|Vol|approx)\.",
    re.IGNORECASE,
)


def get_token_encoding() -> tiktoken.Encoding:
    """Return a cached cl100k_base tiktoken encoding."""
    global _ENCODING
    if _ENCODING is None:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
    return _ENCODING


def count_tokens(text: str) -> int:
    """Count BPE tokens using cl100k_base."""
    if not text:
        return 0
    return len(get_token_encoding().encode(text))


def compute_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash over whitespace-normalized text."""
    normalized = _WHITESPACE_RE.sub(" ", text.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def make_chunk_id(
    strategy: str,
    doc_id: str,
    index: int,
    char_start: int,
    char_end: int,
    content_hash: str,
    is_parent: bool = False,
) -> str:
    """Create a deterministic, collision-resistant chunk ID via uuid5."""
    kind = "parent" if is_parent else "child"
    seed = f"{strategy}:{kind}:{doc_id}:{index}:{char_start}:{char_end}:{content_hash[:16]}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def locate_span(full_text: str, fragment: str, search_from: int = 0) -> tuple[int, int]:
    """Find (char_start, char_end) of `fragment` inside `full_text` cleanly."""
    if not full_text or not fragment:
        pos = min(max(0, search_from), len(full_text))
        return pos, pos

    idx = full_text.find(fragment, max(0, search_from))
    if idx == -1:
        idx = full_text.find(fragment)
    if idx == -1:
        probe = fragment[: min(40, len(fragment))]
        idx = full_text.find(probe, max(0, search_from))
    if idx == -1:
        start = min(max(0, search_from), len(full_text))
        end = min(len(full_text), start + len(fragment))
        return start, end
    return idx, idx + len(fragment)


def resolve_page_number(doc: RawDocument, char_start: int, char_end: int) -> int | None:
    """Infer 1-based PDF page number from character span overlap."""
    if not doc.pages:
        return None
    best_page: int | None = None
    best_overlap = -1
    for page in doc.pages:
        p_start = int(page.get("char_start", 0))
        p_end = int(page.get("char_end", 0))
        overlap = max(0, min(char_end, p_end) - max(char_start, p_start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_page = int(page["page_number"])
    if best_overlap <= 0:
        for page in doc.pages:
            if char_start <= int(page.get("char_end", 0)):
                return int(page["page_number"])
        return int(doc.pages[-1]["page_number"])
    return best_page


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting paragraphs and common abbreviations."""
    if not text.strip():
        return []

    sentences: list[str] = []
    # Protect common abbreviations from premature sentence splits using a placeholder.
    placeholder = "\u0000"
    for paragraph in re.split(r"\n{2,}", text.strip()):
        para = paragraph.strip()
        if not para:
            continue
        protected = _ABBREV_GUARD_RE.sub(
            lambda m: m.group(0).replace(".", placeholder),
            para,
        )
        # Split on sentence-ending punctuation followed by whitespace and sentence-like start.
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`(\[#\-])", protected)
        for part in parts:
            restored = part.replace(placeholder, ".").strip()
            if restored:
                sentences.append(restored)
    return sentences


def build_chunk(
    *,
    doc: RawDocument,
    strategy: str,
    index: int,
    text: str,
    char_start: int,
    char_end: int,
    page_number: int | None = None,
    heading_path: str | None = None,
    parent_id: str | None = None,
    window_before: str | None = None,
    window_after: str | None = None,
    is_parent: bool = False,
    extra: dict[str, Any] | None = None,
) -> Chunk:
    """Construct a fully populated Chunk with deterministic ID and content hash."""
    cleaned = text.strip()
    content_hash = compute_content_hash(cleaned)
    resolved_page = (
        page_number
        if page_number is not None
        else resolve_page_number(doc, char_start, char_end)
    )
    chunk_id = make_chunk_id(
        strategy=strategy,
        doc_id=doc.doc_id,
        index=index,
        char_start=char_start,
        char_end=char_end,
        content_hash=content_hash,
        is_parent=is_parent,
    )
    metadata = ChunkMetadata(
        doc_id=doc.doc_id,
        chunk_id=chunk_id,
        strategy=strategy,
        source_file=doc.source_file,
        file_type=doc.file_type,
        page_number=resolved_page,
        heading_path=heading_path,
        char_start=char_start,
        char_end=char_end,
        char_count=len(cleaned),
        token_count=count_tokens(cleaned),
        parent_id=parent_id,
        window_before=window_before,
        window_after=window_after,
        content_hash=content_hash,
        extra=extra or {},
    )
    return Chunk(text=cleaned, metadata=metadata, is_parent=is_parent)


def deduplicate_chunks(chunks: list[Chunk]) -> tuple[list[Chunk], int]:
    """Deduplicate indexed (non-parent) chunks by SHA-256 content_hash while keeping parents."""
    seen_hashes: set[str] = set()
    kept_children: list[Chunk] = []
    parents_by_id: dict[str, Chunk] = {}
    duplicates_removed = 0

    for chunk in chunks:
        if chunk.is_parent:
            parents_by_id[chunk.metadata.chunk_id] = chunk
            continue
        if not chunk.text.strip():
            continue
        if chunk.metadata.content_hash in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(chunk.metadata.content_hash)
        kept_children.append(chunk)

    referenced_parent_ids = {
        c.metadata.parent_id for c in kept_children if c.metadata.parent_id is not None
    }
    kept_parents = [
        p for pid, p in parents_by_id.items() if pid in referenced_parent_ids
    ]
    return kept_children + kept_parents, duplicates_removed


class BaseChunker(ABC):
    """Abstract base class for all RAG chunking strategies."""

    strategy_name: str

    def __init__(self, config: ChunkingConfig) -> None:
        self.config = config

    @abstractmethod
    def chunk_document(self, doc: RawDocument) -> list[Chunk]:
        """Split a single RawDocument into Chunks."""

    def chunk_documents(self, docs: list[RawDocument]) -> list[Chunk]:
        """Split a list of RawDocuments into Chunks deterministically."""
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


ChunkerFactory = Callable[[ChunkingConfig, BaseEmbedder | None], BaseChunker]


class StrategyRegistry:
    """Registry of named chunking strategies."""

    def __init__(self) -> None:
        self._factories: dict[str, ChunkerFactory] = {}

    def register(self, name: str, factory: ChunkerFactory) -> None:
        self._factories[name] = factory

    def available(self) -> list[str]:
        return list(self._factories.keys())

    def create(
        self,
        name: str,
        config: ChunkingConfig | None = None,
        embedder: BaseEmbedder | None = None,
    ) -> BaseChunker:
        if name not in self._factories:
            valid = ", ".join(self.available())
            raise ValueError(f"Unknown chunking strategy '{name}'. Available: {valid}")
        return self._factories[name](config or ChunkingConfig(), embedder)
