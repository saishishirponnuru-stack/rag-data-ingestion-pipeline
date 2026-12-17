"""Unit tests for all six chunking strategies and edge cases."""

from __future__ import annotations

import pytest

from rag_ingestion.chunkers import (
    FixedSizeChunker,
    HierarchicalChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceWindowChunker,
    StructureAwareChunker,
    create_default_strategy_registry,
)
from rag_ingestion.config import ChunkingConfig
from rag_ingestion.embeddings import FakeEmbedder
from rag_ingestion.schemas import RawDocument


def _make_doc(text: str, file_type: str = "txt", source_file: str = "sample.txt") -> RawDocument:
    return RawDocument(
        doc_id="doc123",
        source_file=source_file,
        file_path=f"/tmp/{source_file}",
        file_type=file_type,
        text=text,
    )


def test_fixed_size_char_and_token_modes() -> None:
    text = "Sentence one about RAG indexing. " * 40
    doc = _make_doc(text)

    char_chunks = FixedSizeChunker(ChunkingConfig(chunk_size=200, chunk_overlap=40, fixed_mode="char")).chunk_document(doc)
    tok_chunks = FixedSizeChunker(ChunkingConfig(token_chunk_size=50, token_chunk_overlap=10, fixed_mode="token")).chunk_document(doc)

    assert len(char_chunks) >= 5
    assert all(c.metadata.char_count <= 200 for c in char_chunks)
    assert len(tok_chunks) >= 3
    assert all(c.metadata.token_count <= 50 for c in tok_chunks)


def test_recursive_chunker_respects_size_and_separators() -> None:
    text = "Paragraph one explains chunking.\n\nParagraph two explains embeddings.\n\nParagraph three explains FAISS."
    doc = _make_doc(text)
    chunks = RecursiveChunker(ChunkingConfig(chunk_size=60, chunk_overlap=10)).chunk_document(doc)
    assert len(chunks) >= 3
    assert all(c.metadata.char_count <= 60 for c in chunks)


def test_sentence_window_stores_neighbor_context() -> None:
    text = (
        "Alpha sentence introduces the topic. "
        "Beta sentence explains the metric. "
        "Gamma sentence describes vector similarity. "
        "Delta sentence explains deduplication. "
        "Epsilon sentence wraps up the section."
    )
    doc = _make_doc(text)
    chunks = SentenceWindowChunker(
        ChunkingConfig(chunk_size=100, chunk_overlap=0, sentence_window_neighbors=1)
    ).chunk_document(doc)

    assert len(chunks) >= 2
    assert chunks[0].metadata.window_after is not None
    assert chunks[-1].metadata.window_before is not None


def test_structure_aware_markdown_enforces_second_pass_bound() -> None:
    long_body = " ".join(["Detail about security controls and retention windows."] * 40)
    md_text = f"# Security Policy\n\n## Retention\n\n{long_body}\n\n## Access\n\nShort access section."
    doc = _make_doc(md_text, file_type="md", source_file="policy.md")

    chunks = StructureAwareChunker(ChunkingConfig(chunk_size=300, chunk_overlap=50)).chunk_document(doc)
    assert len(chunks) > 2
    assert all(c.metadata.char_count <= 300 for c in chunks)
    assert any(c.metadata.heading_path == "Security Policy > Retention" for c in chunks)


def test_structure_aware_python_ast_and_syntax_fallback() -> None:
    py_text = (
        "CONST = 42\n\n"
        "def helper(x: int) -> int:\n    return x * 2\n\n"
        "class Engine:\n    def run(self) -> str:\n        return 'ok'\n"
    )
    py_doc = _make_doc(py_text, file_type="py", source_file="mod.py")
    chunks = StructureAwareChunker(ChunkingConfig(chunk_size=500, chunk_overlap=50)).chunk_document(py_doc)
    headings = {c.metadata.heading_path for c in chunks}
    assert "def helper" in headings
    assert "class Engine" in headings

    bad_py = _make_doc("def broken(:\n    pass", file_type="py", source_file="broken.py")
    fallback_chunks = StructureAwareChunker(ChunkingConfig(chunk_size=200, chunk_overlap=20)).chunk_document(bad_py)
    assert len(fallback_chunks) == 1


def test_structure_aware_pdf_keeps_page_boundaries() -> None:
    doc = RawDocument(
        doc_id="pdf1",
        source_file="manual.pdf",
        file_path="/tmp/manual.pdf",
        file_type="pdf",
        text="Page one alpha.\n\nPage two beta.",
        pages=[
            {"page_number": 1, "text": "Page one alpha.", "char_start": 0, "char_end": 15},
            {"page_number": 2, "text": "Page two beta.", "char_start": 17, "char_end": 31},
        ],
    )
    chunks = StructureAwareChunker(ChunkingConfig(chunk_size=500, chunk_overlap=50)).chunk_document(doc)
    assert [c.metadata.page_number for c in chunks] == [1, 2]


def test_semantic_chunker_handles_topics_and_short_docs() -> None:
    embedder = FakeEmbedder()
    cfg = ChunkingConfig(semantic_min_chunk_chars=50, semantic_max_chunk_chars=300)
    chunker = SemanticChunker(cfg, embedder=embedder)

    short_doc = _make_doc("Just one sentence. And a second one.")
    short_chunks = chunker.chunk_document(short_doc)
    assert len(short_chunks) == 1

    multi_topic = (
        "Kubernetes pods schedule containers on worker nodes. "
        "Cluster autoscalers adjust node counts dynamically. "
        "Kubernetes ingress controllers route HTTPS traffic. "
        "Sourdough bread fermentation requires wild yeast starter. "
        "Baking loaves in Dutch ovens traps steam for crisp crusts. "
        "Scoring dough controls oven spring expansion."
    )
    multi_chunks = chunker.chunk_document(_make_doc(multi_topic))
    assert len(multi_chunks) >= 2
    assert all(c.metadata.char_count <= cfg.semantic_max_chunk_chars for c in multi_chunks)


def test_hierarchical_links_children_to_parents() -> None:
    text = ("Detailed architectural paragraph about RAG pipelines and indexing. " * 35).strip()
    doc = _make_doc(text)
    cfg = ChunkingConfig(
        hierarchical_parent_size=600,
        hierarchical_parent_overlap=60,
        hierarchical_child_size=180,
        hierarchical_child_overlap=20,
    )
    all_chunks = HierarchicalChunker(cfg).chunk_document(doc)
    parents = {c.metadata.chunk_id: c for c in all_chunks if c.is_parent}
    children = [c for c in all_chunks if not c.is_parent]

    assert len(parents) >= 2
    assert len(children) > len(parents)
    assert all(c.metadata.parent_id in parents for c in children)


@pytest.mark.parametrize(
    "strategy_name",
    ["fixed_size", "recursive", "sentence_window", "structure_aware", "semantic", "hierarchical"],
)
def test_all_chunkers_handle_empty_unicode_and_huge_strings(strategy_name: str) -> None:
    registry = create_default_strategy_registry()
    cfg = ChunkingConfig(
        chunk_size=150,
        chunk_overlap=20,
        semantic_max_chunk_chars=180,
        hierarchical_child_size=150,
        hierarchical_child_overlap=20,
    )
    chunker = registry.create(strategy_name, config=cfg, embedder=FakeEmbedder())

    assert chunker.chunk_document(_make_doc("   \n\n  ")) == []

    unicode_doc = _make_doc("Café résumé naïve 🚀 vector search works cleanly across UTF-8 text.")
    u_chunks = [c for c in chunker.chunk_document(unicode_doc) if not c.is_parent]
    assert len(u_chunks) >= 1
    assert "Café" in u_chunks[0].text

    huge_token_doc = _make_doc("A" * 600)
    h_chunks = [c for c in chunker.chunk_document(huge_token_doc) if not c.is_parent]
    assert len(h_chunks) >= 2
    assert all(c.metadata.char_count <= 250 for c in h_chunks)
