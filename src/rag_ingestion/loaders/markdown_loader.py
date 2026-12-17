"""Markdown (.md) document loader."""

from __future__ import annotations

from pathlib import Path

from rag_ingestion.loaders.base import make_doc_id
from rag_ingestion.loaders.cleaner import clean_text
from rag_ingestion.schemas import RawDocument


class MarkdownLoader:
    """Loads UTF-8 Markdown files while preserving heading and code-block structure."""

    supported_extensions: tuple[str, ...] = (".md", ".markdown")

    def load(self, path: Path) -> RawDocument:
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned = clean_text(raw, preserve_indentation=True, strip_page_noise=False)
        source_file = path.name
        return RawDocument(
            doc_id=make_doc_id(source_file),
            source_file=source_file,
            file_path=str(path),
            file_type="md",
            text=cleaned,
            metadata={"char_count": len(cleaned)},
        )
