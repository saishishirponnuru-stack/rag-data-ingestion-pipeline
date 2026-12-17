"""Strategy 4: Structure-Aware chunker adapting to Markdown, PDF pages, Python AST, and JSON."""

from __future__ import annotations

import ast
import json
import re

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from rag_ingestion.chunkers.base import BaseChunker, build_chunk, locate_span
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.schemas import Chunk, RawDocument

_MD_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]
_PDF_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9\s\-:]{4,60})$")


class StructureAwareChunker(BaseChunker):
    """Splits documents along structural boundaries with mandatory size-bounded refinement."""

    strategy_name = "structure_aware"

    def __init__(self, config: ChunkingConfig) -> None:
        super().__init__(config)
        self._md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=_MD_HEADERS,
            strip_headers=False,
        )
        self._bound_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_document(self, doc: RawDocument) -> list[Chunk]:
        if not doc.text.strip():
            return []

        if doc.file_type in {"md", "markdown"}:
            return self._chunk_markdown(doc)
        if doc.file_type == "pdf":
            return self._chunk_pdf(doc)
        if doc.file_type == "py":
            return self._chunk_python(doc)
        if doc.file_type == "json":
            return self._chunk_json(doc)
        return self._chunk_plain_structured(doc)

    def _emit_bounded_segments(
        self,
        doc: RawDocument,
        segments: list[tuple[str, str | None, int | None, int, int]],
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        idx = 0
        for text, heading_path, page_num, seg_start, _seg_end in segments:
            if not text.strip():
                continue
            pieces = (
                [text]
                if len(text) <= self.config.chunk_size
                else self._bound_splitter.split_text(text)
            )
            local_cursor = seg_start
            for piece in pieces:
                if not piece.strip():
                    continue
                c_start, c_end = locate_span(doc.text, piece.strip(), search_from=local_cursor)
                chunks.append(
                    build_chunk(
                        doc=doc,
                        strategy=self.strategy_name,
                        index=idx,
                        text=piece,
                        char_start=c_start,
                        char_end=c_end,
                        page_number=page_num,
                        heading_path=heading_path,
                    )
                )
                local_cursor = max(seg_start, c_start + 1)
                idx += 1
        return chunks

    def _chunk_markdown(self, doc: RawDocument) -> list[Chunk]:
        header_docs = self._md_splitter.split_text(doc.text)
        segments: list[tuple[str, str | None, int | None, int, int]] = []
        cursor = 0
        for hdoc in header_docs:
            content = hdoc.page_content.strip()
            if not content:
                continue
            levels = [
                hdoc.metadata[key]
                for key in ("h1", "h2", "h3")
                if key in hdoc.metadata and hdoc.metadata[key]
            ]
            heading_path = " > ".join(levels) if levels else None
            s_start, s_end = locate_span(doc.text, content, search_from=cursor)
            segments.append((content, heading_path, None, s_start, s_end))
            cursor = max(0, s_start + 1)
        return self._emit_bounded_segments(doc, segments)

    def _chunk_pdf(self, doc: RawDocument) -> list[Chunk]:
        if not doc.pages:
            return self._chunk_plain_structured(doc)

        segments: list[tuple[str, str | None, int | None, int, int]] = []
        for page in doc.pages:
            page_num = int(page["page_number"])
            page_text = str(page["text"]).strip()
            if not page_text:
                continue
            first_lines = [ln.strip() for ln in page_text.splitlines()[:3] if ln.strip()]
            detected_heading = next(
                (ln for ln in first_lines if _PDF_HEADING_RE.match(ln)),
                f"Page {page_num}",
            )
            p_start = int(page.get("char_start", 0))
            p_end = int(page.get("char_end", p_start + len(page_text)))
            segments.append((page_text, detected_heading, page_num, p_start, p_end))
        return self._emit_bounded_segments(doc, segments)

    def _chunk_python(self, doc: RawDocument) -> list[Chunk]:
        try:
            tree = ast.parse(doc.text)
        except SyntaxError:
            return self._chunk_plain_structured(doc)

        lines = doc.text.splitlines(keepends=True)
        line_offsets: list[int] = []
        running = 0
        for ln in lines:
            line_offsets.append(running)
            running += len(ln)

        segments: list[tuple[str, str | None, int | None, int, int]] = []
        top_nodes = [
            node
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if not top_nodes:
            return self._chunk_plain_structured(doc)

        first_line = top_nodes[0].lineno
        if first_line > 1:
            preamble = "".join(lines[: first_line - 1]).strip()
            if preamble:
                segments.append((preamble, "module_preamble", None, 0, len(preamble)))

        for node in top_nodes:
            start_ln = max(1, node.lineno) - 1
            end_ln = getattr(node, "end_lineno", node.lineno)
            block_text = "".join(lines[start_ln:end_ln]).strip()
            if not block_text:
                continue
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            heading = f"{kind} {node.name}"
            s_start = line_offsets[start_ln] if start_ln < len(line_offsets) else 0
            s_end = s_start + len(block_text)
            segments.append((block_text, heading, None, s_start, s_end))

        return self._emit_bounded_segments(doc, segments)

    def _chunk_json(self, doc: RawDocument) -> list[Chunk]:
        try:
            parsed = json.loads(doc.text)
        except json.JSONDecodeError:
            return self._chunk_plain_structured(doc)

        items: list[tuple[str, str]] = []
        if isinstance(parsed, dict):
            for key, val in parsed.items():
                if isinstance(val, list):
                    for idx, elem in enumerate(val):
                        snippet = json.dumps(elem, indent=2, ensure_ascii=False)
                        items.append((snippet, f"{key}[{idx}]"))
                else:
                    snippet = json.dumps({key: val}, indent=2, ensure_ascii=False)
                    items.append((snippet, key))
        elif isinstance(parsed, list):
            for idx, elem in enumerate(parsed):
                snippet = json.dumps(elem, indent=2, ensure_ascii=False)
                items.append((snippet, f"item[{idx}]"))

        if not items:
            return self._chunk_plain_structured(doc)

        segments: list[tuple[str, str | None, int | None, int, int]] = []
        cursor = 0
        for snippet, heading in items:
            s_start, s_end = locate_span(doc.text, snippet, search_from=cursor)
            segments.append((snippet, heading, None, s_start, s_end))
            cursor = max(0, s_start + 1)
        return self._emit_bounded_segments(doc, segments)

    def _chunk_plain_structured(self, doc: RawDocument) -> list[Chunk]:
        segments = [(doc.text, doc.source_file, None, 0, len(doc.text))]
        return self._emit_bounded_segments(doc, segments)
