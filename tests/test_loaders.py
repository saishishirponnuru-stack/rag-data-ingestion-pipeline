"""Unit tests for document loaders and text cleaner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fpdf import FPDF

from rag_ingestion.loaders import (
    JSONLoader,
    MarkdownLoader,
    PDFLoader,
    PythonCodeLoader,
    TextLoader,
    clean_text,
    create_default_registry,
)


def test_clean_text_normalizes_unicode_crlf_and_page_noise() -> None:
    raw = "Page 1 of 5\r\n\u201cHello\u201d\u200b   world\u2014test\r\n\r\n\r\nConfidential - Internal Use Only\r\n"
    cleaned = clean_text(raw)
    assert cleaned == '"Hello" world--test'


def test_text_and_markdown_loaders(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Line one.\r\n\r\nLine two.", encoding="utf-8")
    md_file = tmp_path / "guide.md"
    md_file.write_text("# Heading\n\n```python\n  x = 1\n```", encoding="utf-8")

    txt_doc = TextLoader().load(txt_file)
    md_doc = MarkdownLoader().load(md_file)

    assert txt_doc.file_type == "txt"
    assert txt_doc.source_file == "notes.txt"
    assert "Line one." in txt_doc.text
    assert md_doc.file_type == "md"
    assert "  x = 1" in md_doc.text


def test_pdf_loader_preserves_page_provenance(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    pdf.add_page()
    pdf.cell(0, 10, "First page content about vector indexes.")
    pdf.add_page()
    pdf.cell(0, 10, "Second page content about retention policy.")
    pdf.output(str(pdf_path))

    doc = PDFLoader().load(pdf_path)
    assert doc.file_type == "pdf"
    assert len(doc.pages) == 2
    assert doc.pages[0]["page_number"] == 1
    assert doc.pages[1]["page_number"] == 2
    assert "First page" in doc.pages[0]["text"]
    assert "Second page" in doc.pages[1]["text"]


def test_python_and_json_loaders(tmp_path: Path) -> None:
    py_file = tmp_path / "mod.py"
    py_file.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    json_file = tmp_path / "data.json"
    json_file.write_text(json.dumps({"items": [{"id": 1, "name": "Alpha"}]}), encoding="utf-8")

    py_doc = PythonCodeLoader().load(py_file)
    json_doc = JSONLoader().load(json_file)

    assert py_doc.file_type == "py"
    assert "def add" in py_doc.text
    assert json_doc.file_type == "json"
    assert '"name": "Alpha"' in json_doc.text


def test_registry_rejects_unknown_extension(tmp_path: Path) -> None:
    unknown = tmp_path / "archive.bin"
    unknown.write_bytes(b"\x00\x01")
    registry = create_default_registry()
    with pytest.raises(ValueError, match="No DocumentLoader registered"):
        registry.load_file(unknown)
