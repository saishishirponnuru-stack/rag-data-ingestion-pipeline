"""DocumentLoader protocol, registry, and directory loading helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol, runtime_checkable

from rag_ingestion.schemas import RawDocument


def make_doc_id(source_file: str) -> str:
    """Create a deterministic document identifier from the relative source filename."""
    return hashlib.sha256(source_file.encode("utf-8")).hexdigest()[:16]


@runtime_checkable
class DocumentLoader(Protocol):
    """Protocol implemented by all file-type document loaders."""

    supported_extensions: tuple[str, ...]

    def load(self, path: Path) -> RawDocument:
        """Load and normalize a single file into a RawDocument."""
        ...


class LoaderRegistry:
    """Registry mapping lowercase file extensions to DocumentLoader instances."""

    def __init__(self) -> None:
        self._loaders: dict[str, DocumentLoader] = {}

    def register(self, loader: DocumentLoader) -> None:
        for ext in loader.supported_extensions:
            self._loaders[ext.lower()] = loader

    def get(self, path: Path) -> DocumentLoader | None:
        return self._loaders.get(path.suffix.lower())

    def supported_extensions(self) -> list[str]:
        return sorted(self._loaders.keys())

    def load_file(self, path: Path) -> RawDocument:
        loader = self.get(path)
        if loader is None:
            raise ValueError(f"No DocumentLoader registered for extension '{path.suffix}' ({path})")
        return loader.load(path)

    def load_directory(self, directory: Path) -> list[RawDocument]:
        """Recursively load all supported files sorted deterministically by path."""
        if not directory.exists():
            raise FileNotFoundError(f"Raw corpus directory does not exist: {directory}")

        docs: list[RawDocument] = []
        for file_path in sorted(directory.rglob("*")):
            if file_path.is_file() and self.get(file_path) is not None:
                docs.append(self.load_file(file_path))
        return docs
