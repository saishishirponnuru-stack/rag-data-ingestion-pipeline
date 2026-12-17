"""Document loader exports and default registry factory."""

from __future__ import annotations

from pathlib import Path

from rag_ingestion.loaders.base import DocumentLoader, LoaderRegistry, make_doc_id
from rag_ingestion.loaders.cleaner import clean_text
from rag_ingestion.loaders.code_loader import JSONLoader, PythonCodeLoader
from rag_ingestion.loaders.markdown_loader import MarkdownLoader
from rag_ingestion.loaders.pdf_loader import DoclingPDFAdapterStub, PDFLoader
from rag_ingestion.loaders.txt_loader import TextLoader
from rag_ingestion.schemas import RawDocument


def create_default_registry() -> LoaderRegistry:
    """Create a LoaderRegistry pre-populated with all supported Week 1 loaders."""
    registry = LoaderRegistry()
    registry.register(TextLoader())
    registry.register(MarkdownLoader())
    registry.register(PDFLoader())
    registry.register(PythonCodeLoader())
    registry.register(JSONLoader())
    return registry


def load_corpus(directory: Path) -> list[RawDocument]:
    """Load all supported files in `directory` using the default registry."""
    return create_default_registry().load_directory(directory)


__all__ = [
    "DoclingPDFAdapterStub",
    "DocumentLoader",
    "JSONLoader",
    "LoaderRegistry",
    "MarkdownLoader",
    "PDFLoader",
    "PythonCodeLoader",
    "TextLoader",
    "clean_text",
    "create_default_registry",
    "load_corpus",
    "make_doc_id",
]
