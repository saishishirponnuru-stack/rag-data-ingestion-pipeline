"""PDF (.pdf) document loader with page-by-page provenance and Docling adapter stub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pypdf import PdfReader

from rag_ingestion.loaders.base import make_doc_id
from rag_ingestion.loaders.cleaner import clean_text
from rag_ingestion.schemas import RawDocument


class PDFLoader:
    """Loads PDF files page by page using pypdf and preserves per-page provenance."""

    supported_extensions: tuple[str, ...] = (".pdf",)

    def load(self, path: Path) -> RawDocument:
        reader = PdfReader(str(path))
        pages: list[dict[str, Any]] = []
        combined_parts: list[str] = []
        cursor = 0

        for idx, page in enumerate(reader.pages, start=1):
            raw_page_text = page.extract_text() or ""
            cleaned_page = clean_text(
                raw_page_text,
                preserve_indentation=False,
                strip_page_noise=True,
            )
            if not cleaned_page:
                continue
            if combined_parts:
                cursor += 2  # "\n\n" separator
            char_start = cursor
            char_end = char_start + len(cleaned_page)
            pages.append(
                {
                    "page_number": idx,
                    "text": cleaned_page,
                    "char_start": char_start,
                    "char_end": char_end,
                }
            )
            combined_parts.append(cleaned_page)
            cursor = char_end

        full_text = "\n\n".join(combined_parts)
        source_file = path.name
        return RawDocument(
            doc_id=make_doc_id(source_file),
            source_file=source_file,
            file_path=str(path),
            file_type="pdf",
            text=full_text,
            pages=pages,
            metadata={
                "page_count": len(reader.pages),
                "extracted_pages": len(pages),
                "parser": "pypdf",
            },
        )


class DoclingPDFAdapterStub:
    """Optional production upgrade stub for layout-aware PDF/table extraction via Docling.

    Week 1 uses pure-Python `pypdf` for lightweight local execution. Production teams
    needing complex multi-column layout recovery, OCR, or structured table-to-Markdown
    conversion can plug in `docling.document_converter.DocumentConverter` here without
    changing downstream chunkers or schemas.
    """

    supported_extensions: tuple[str, ...] = (".pdf",)

    def load(self, path: Path) -> RawDocument:
        try:
            from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency 'docling' is not installed. "
                "Use PDFLoader (pypdf) or install docling for advanced layout parsing."
            ) from exc

        converter = DocumentConverter()
        result = converter.convert(str(path))
        markdown_text = clean_text(
            result.document.export_to_markdown(),
            preserve_indentation=True,
            strip_page_noise=False,
        )
        source_file = path.name
        return RawDocument(
            doc_id=make_doc_id(source_file),
            source_file=source_file,
            file_path=str(path),
            file_type="pdf",
            text=markdown_text,
            metadata={"parser": "docling"},
        )
