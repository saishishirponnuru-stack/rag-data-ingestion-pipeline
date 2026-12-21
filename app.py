"""Lightweight Streamlit Chunk Inspector, Benchmark Dashboard & Live Search Sandbox."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pandas as pd
import streamlit as st

from rag_ingestion.config import EmbeddingConfig, IngestionConfig, RetrievalConfig
from rag_ingestion.embeddings import create_embedder
from rag_ingestion.retrieval import (
    ContextResolver,
    CrossEncoderReranker,
    create_default_retriever_registry,
)
from rag_ingestion.schemas import Chunk, MetadataFilter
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


@st.cache_resource(show_spinner=False)
def get_cross_encoder_reranker() -> CrossEncoderReranker:
    """Create one lazily loaded reranker per Streamlit process."""
    return CrossEncoderReranker()


@st.cache_resource(show_spinner=False)
def get_week2_registry(
    index_strategy: str,
    model_name: str,
):
    """Cache dense and lexical backends for an index/model pair."""
    store = load_all_stores()[index_strategy]
    embedder = get_query_embedder(model_name)
    dense_registry = create_default_retriever_registry(
        store=store, embedder=embedder, config=RetrievalConfig()
    )
    return store, embedder, dense_registry


@st.cache_resource(show_spinner=False)
def get_week2_retriever(
    index_strategy: str,
    model_name: str,
    strategy: str,
    fusion_method: str,
    alpha: float,
    mmr_lambda: float,
):
    """Cache one retriever by exactly the settings that affect its behavior."""
    store, embedder, base_registry = get_week2_registry(index_strategy, model_name)
    if strategy in {"dense", "bm25"}:
        return store, base_registry.create(strategy)
    config = RetrievalConfig(
        candidate_k=20,
        strategy=strategy,  # type: ignore[arg-type]
        fusion_method=fusion_method,  # type: ignore[arg-type]
        alpha=alpha,
        mmr_lambda=mmr_lambda,
    )
    reranker = get_cross_encoder_reranker() if strategy == "rerank" else None
    registry = create_default_retriever_registry(
        store=store, embedder=embedder, config=config, reranker=reranker
    )
    return store, registry.create(strategy)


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

    tab_bench, tab_chunks, tab_search, tab_ret = st.tabs(
        [
            "Benchmark Results",
            "Chunk Boundary Viewer",
            "Live Search Sandbox",
            "Retrieval Pipeline (Week 2)",
        ]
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

    with tab_ret:
        st.subheader("Week 2 Retrieval Pipeline Explorer")
        ret_csv = REPORTS_DIR / "retrieval_results.csv"
        ret_chart = CHARTS_DIR / "retrieval_pipeline_comparison.png"
        if ret_csv.exists():
            st.markdown("**Week 2 Retrieval Benchmark Summary**")
            st.dataframe(pd.read_csv(ret_csv), use_container_width=True, hide_index=True)
        if ret_chart.exists():
            st.image(str(ret_chart), use_container_width=True)

        if stores:
            available = list(stores.keys())
            r_col1, r_col2, r_col3, r_col4 = st.columns(4)
            idx_choice = r_col1.selectbox(
                "Index Strategy",
                available,
                index=available.index("sentence_window") if "sentence_window" in available else 0,
                key="w2_idx",
            )
            ret_choice = r_col2.selectbox(
                "Retrieval Strategy",
                ["dense", "bm25", "hybrid", "mmr", "rerank"],
                index=2,
                key="w2_ret",
            )
            fusion_choice = r_col3.selectbox(
                "Hybrid Fusion",
                ["rrf", "weighted"],
                index=0,
                key="w2_fusion",
            )
            w2_top_k = r_col4.slider("Top-K", min_value=1, max_value=10, value=5, key="w2_topk")

            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            alpha_val = p_col1.slider("Hybrid Alpha (Dense Weight)", 0.0, 1.0, 0.5, 0.05)
            lambda_val = p_col2.slider("MMR Lambda (Relevance)", 0.0, 1.0, 0.5, 0.05)
            source_options = ["All"] + sorted({c.metadata.source_file for c in stores[idx_choice].chunks})
            source_filter = p_col3.selectbox("Filter Source File", source_options, key="w2_src")
            expand_win = p_col4.checkbox("Expand Sentence Window", value=False, key="w2_win")

            with st.form("w2_retrieval_form"):
                w2_query = st.text_input(
                    "Week 2 Query",
                    value="What error code is returned when a PDF exceeds 100 MB?",
                    key="w2_query",
                )
                run_retrieval = st.form_submit_button("Run Retrieval")

            if run_retrieval and w2_query.strip():
                active_store = stores[idx_choice]
                timings: dict[str, float] = {}
                started = time.perf_counter()
                try:
                    with st.spinner("Preparing retrieval pipeline…"):
                        active_store, active_ret = get_week2_retriever(
                            idx_choice,
                            active_store.manifest.embedding_model,
                            ret_choice,
                            fusion_choice,
                            alpha_val,
                            lambda_val,
                        )
                    timings["pipeline cache lookup"] = time.perf_counter() - started
                except Exception as exc:
                    st.error(f"Could not prepare retrieval pipeline: {exc}")
                    st.stop()
                flt = MetadataFilter(source_file=None if source_filter == "All" else source_filter)
                started = time.perf_counter()
                try:
                    label = "Reranking results with the Cross-Encoder…" if ret_choice == "rerank" else "Retrieving results…"
                    with st.spinner(label):
                        raw_hits = active_ret.retrieve(
                            w2_query,
                            top_k=w2_top_k,
                            filters=None if flt.is_empty() else flt,
                        )
                except Exception as exc:
                    st.error(f"Retrieval failed: {exc}")
                    st.stop()
                timings["retrieval"] = time.perf_counter() - started
                started = time.perf_counter()
                resolved_hits = ContextResolver(parents=active_store.parents).resolve_hits(
                    raw_hits,
                    resolve_parents=True,
                    expand_sentence_window=expand_win,
                )
                timings["context resolution"] = time.perf_counter() - started
                timings["total"] = sum(timings.values())
                st.session_state["w2_last_results"] = (idx_choice, resolved_hits)
                st.session_state["w2_last_timings"] = timings

            previous = st.session_state.get("w2_last_results")
            if previous and previous[0] == idx_choice:
                resolved_hits = previous[1]
                st.caption(
                    "Week 2 timings: "
                    + " · ".join(
                        f"{name} {duration * 1000:.1f} ms"
                        for name, duration in st.session_state["w2_last_timings"].items()
                    )
                )
                for hit in resolved_hits:
                    m = hit.chunk.metadata
                    with st.container(border=True):
                        st.caption(
                            f"Rank #{hit.rank} | Score={hit.score:.4f} | {m.source_file}"
                            f"{f' (p.{m.page_number})' if m.page_number else ''}"
                            f"{f' | {m.heading_path}' if m.heading_path else ''}"
                        )
                        st.text(str(m.extra.get("expanded_text", hit.chunk.text)))
                        if hit.parent_chunk is not None:
                            with st.expander("Resolved Parent Block"):
                                st.text(hit.parent_chunk.text)


if __name__ == "__main__":
    main()
