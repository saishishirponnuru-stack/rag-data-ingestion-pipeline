"""Source code (.py) and structured JSON (.json) document loaders."""

from __future__ import annotations

import json
from pathlib import Path

from rag_ingestion.loaders.base import make_doc_id
from rag_ingestion.loaders.cleaner import clean_text
from rag_ingestion.schemas import RawDocument


class PythonCodeLoader:
    """Loads Python source files while preserving indentation and docstrings."""

    supported_extensions: tuple[str, ...] = (".py",)

    def load(self, path: Path) -> RawDocument:
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned = clean_text(raw, preserve_indentation=True, strip_page_noise=False)
        source_file = path.name
        return RawDocument(
            doc_id=make_doc_id(source_file),
            source_file=source_file,
            file_path=str(path),
            file_type="py",
            text=cleaned,
            metadata={"line_count": len(cleaned.splitlines())},
        )


class JSONLoader:
    """Loads JSON knowledge-base files as consistently formatted UTF-8 text."""

    supported_extensions: tuple[str, ...] = (".json",)

    def load(self, path: Path) -> RawDocument:
        raw = path.read_text(encoding="utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            formatted = raw

        cleaned = clean_text(formatted, preserve_indentation=True, strip_page_noise=False)
        source_file = path.name
        return RawDocument(
            doc_id=make_doc_id(source_file),
            source_file=source_file,
            file_path=str(path),
            file_type="json",
            text=cleaned,
            metadata={"char_count": len(cleaned)},
        )
