"""Lightweight Streamlit Chunk Inspector, Benchmark Dashboard & Live Search Sandbox."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pandas as pd
import streamlit as st

from rag_ingestion.config import EmbeddingConfig, IngestionConfig
from rag_ingestion.embeddings import create_embedder
from rag_ingestion.schemas import Chunk
from rag_ingestion.vectorstore import FAISSVectorStore

st.set_page_config(
    page_title="RAG Data Ingestion Inspector",
    page_icon="📚",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
CONFIG = IngestionConfig(project_root=ROOT)
INDEXES_DIR = CONFIG.resolved_indexes_dir()
REPORTS_DIR = CONFIG.resolved_reports_dir()
CHARTS_DIR = CONFIG.resolved_charts_dir()
EVAL_PATH = CONFIG.resolved_eval_dataset_path()

STRATEGIES = [
    "fixed_size",
    "recursive",
    "sentence_window",
    "structure_aware",
    "semantic",
    "hierarchical",
]


@st.cache_data(show_spinner=False)
def load_reports() -> tuple[dict | None, pd.DataFrame | None, pd.DataFrame | None]:
    summary_path = REPORTS_DIR / "results.json"
    results_csv = REPORTS_DIR / "results.csv"
    ablation_csv = REPORTS_DIR / "ablation.csv"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    results_df = pd.read_csv(results_csv) if results_csv.exists() else None
    ablation_df = pd.read_csv(ablation_csv) if ablation_csv.exists() else None
    return summary, results_df, ablation_df


@st.cache_resource(show_spinner="Loading FAISS indexes...")
def load_all_stores() -> dict[str, FAISSVectorStore]:
    stores: dict[str, FAISSVectorStore] = {}
    for strategy in STRATEGIES:
        idx_dir = INDEXES_DIR / strategy
        if (idx_dir / "manifest.json").exists():
            stores[strategy] = FAISSVectorStore.load(idx_dir)
    return stores


@st.cache_resource(show_spinner="Loading local embedding model...")
def get_query_embedder(model_name: str):
    use_fake = model_name == "fake-hash-embedder"
    return create_embedder(EmbeddingConfig(model_name=model_name, use_fake=use_fake))


@st.cache_data(show_spinner=False)
def load_sample_questions() -> list[dict]:
    if not EVAL_PATH.exists():
        return []
    return json.loads(EVAL_PATH.read_text(encoding="utf-8"))


def _render_chunk_card(chunk: Chunk, index_num: int, parent_lookup: dict[str, Chunk]) -> None:
    m = chunk.metadata
    badge = (
        f"Chunk #{index_num} | {m.char_count} chars | {m.token_count} tokens"
        f"{f' | p.{m.page_number}' if m.page_number else ''}"
    )
    with st.container(border=True):
        st.caption(badge)
        if m.heading_path:
            st.markdown(f"**Heading / Scope:** `{m.heading_path}`")
        st.text(chunk.text)
        with st.expander("Metadata & Provenance"):
            st.json(
                {
                    "chunk_id": m.chunk_id,
                    "char_span": [m.char_start, m.char_end],
                    "content_hash": m.content_hash[:16] + "...",
                    "parent_id": m.parent_id,
                    "window_before": m.window_before,
                    "window_after": m.window_after,
                }
            )
            if m.parent_id and m.parent_id in parent_lookup:
                st.markdown("**Linked Parent Block:**")
                st.text(parent_lookup[m.parent_id].text)


def main() -> None:
    st.title("RAG Data Ingestion Pipeline — Week 1 Inspector")
    st.caption(
        "Compare 6 chunking strategies, inspect exact chunk boundaries & provenance metadata, "
        "and run live semantic queries across local FAISS indexes."
    )

    summary, results_df, ablation_df = load_reports()
    stores = load_all_stores()

    tab_bench, tab_chunks, tab_search = st.tabs(
        ["Benchmark Results", "Chunk Boundary Viewer", "Live Search Sandbox"]
    )

    with tab_bench:
        if summary is None or results_df is None:
            st.warning(
                "No benchmark reports found yet. Run `python -m rag_ingestion.cli benchmark` first."
            )
        else:
            best_mrr = summary.get("best_strategy_by_mrr", "-")
            best_ndcg = summary.get("best_strategy_by_ndcg5", "-")
            primary_rows = [
                r
                for r in summary["strategies"]
                if not (r["strategy"] == "hierarchical" and r["eval_mode"] == "child_only")
            ]
            winner_row = next((r for r in primary_rows if r["strategy"] == best_mrr), primary_rows[0])

            st.success(
                f"Top Strategy by MRR: **{best_mrr}** (MRR = {winner_row['mrr']:.3f}, "
                f"Hit@5 = {winner_row['hit_at_5']:.3f}, NDCG@5 = {winner_row['ndcg_at_5']:.3f}) | "
                f"Best by NDCG@5: **{best_ndcg}**"
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Embedding Model", summary["embedding_model"].split("/")[-1])
            c2.metric("Golden Queries", summary["eval_question_count"])
            c3.metric("Winner MRR", f"{winner_row['mrr']:.3f}")
            c4.metric("Winner Hit@5", f"{winner_row['hit_at_5']:.3f}")

            st.subheader("Strategy Comparison Table")
            st.dataframe(results_df, use_container_width=True, hide_index=True)

            chart_files = [
                ("Retrieval Metrics Across Strategies", CHARTS_DIR / "retrieval_metrics_comparison.png"),
                ("Chunk Distribution & Boundary Quality", CHARTS_DIR / "chunk_distribution_and_breaks.png"),
                ("Recursive Size/Overlap Ablation", CHARTS_DIR / "recursive_ablation_curve.png"),
            ]
            for title, path in chart_files:
                if path.exists():
                    st.subheader(title)
                    st.image(str(path), use_container_width=True)

            if ablation_df is not None:
                st.subheader("Recursive Chunk-Size & Overlap Ablation")
                st.dataframe(ablation_df, use_container_width=True, hide_index=True)

    with tab_chunks:
        if not stores:
            st.warning("No FAISS indexes found. Run `python -m rag_ingestion.cli ingest --strategy all`.")
        else:
            available = list(stores.keys())
            first_store = stores[available[0]]
            sources = sorted({c.metadata.source_file for c in first_store.chunks})

            ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 1.5, 1.5, 1])
            selected_source = ctrl1.selectbox("Source Document", sources)
            strat_a = ctrl2.selectbox("Strategy A", available, index=0)
            strat_b = ctrl3.selectbox(
                "Strategy B",
                available,
                index=min(3, len(available) - 1),
            )
            max_cards = ctrl4.slider("Max Chunks", min_value=2, max_value=25, value=8)

            col_left, col_right = st.columns(2)
            for col, strat in [(col_left, strat_a), (col_right, strat_b)]:
                store = stores[strat]
                doc_chunks = [c for c in store.chunks if c.metadata.source_file == selected_source]
                with col:
                    st.subheader(f"{strat} ({len(doc_chunks)} chunks)")
                    for i, ch in enumerate(doc_chunks[:max_cards], start=1):
                        _render_chunk_card(ch, i, store.parents)

    with tab_search:
        if not stores:
            st.warning("No FAISS indexes found. Run `python -m rag_ingestion.cli ingest --strategy all`.")
        else:
            sample_qs = load_sample_questions()
            default_q = (
                sample_qs[0]["question"]
                if sample_qs
                else "What is the default embedding model and output dimension?"
            )
            if sample_qs:
                q_labels = ["Custom query..."] + [f"{q['id']}: {q['question']}" for q in sample_qs]
                picked = st.selectbox("Optional: Pick a Golden Benchmark Question", q_labels)
                if picked != "Custom query...":
                    default_q = picked.split(": ", 1)[1]

            s1, s2, s3 = st.columns([4, 1, 1.4])
            query_text = s1.text_input("Search Query", value=default_q)
            top_k = s2.slider("Top-K", min_value=1, max_value=5, value=3)
            resolve_parent = s3.checkbox("Resolve Hierarchical Parents", value=True)

            if query_text.strip():
                sample_manifest = next(iter(stores.values())).manifest
                embedder = get_query_embedder(sample_manifest.embedding_model)
                q_vec = embedder.embed_query(query_text)

                st.markdown("---")
                row1 = st.columns(3)
                row2 = st.columns(3)
                grid_cols = row1 + row2
                for col, strat in zip(grid_cols, STRATEGIES, strict=True):
                    if strat not in stores:
                        continue
                    store = stores[strat]
                    hits = store.search_vector(q_vec, top_k=top_k)
                    with col:
                        st.markdown(f"### `{strat}`")
                        for hit in hits:
                            m = hit.chunk.metadata
                            with st.container(border=True):
                                st.caption(
                                    f"#{hit.rank} | sim={hit.score:.4f} | {m.source_file}"
                                    f"{f' (p.{m.page_number})' if m.page_number else ''}"
                                )
                                if resolve_parent and hit.parent_chunk is not None:
                                    st.markdown("**Resolved Parent:**")
                                    st.text(hit.parent_chunk.text[:450])
                                else:
                                    st.text(hit.chunk.text[:450])


if __name__ == "__main__":
    main()
