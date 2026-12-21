# RAG Data Ingestion Pipeline (Week 1)

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS%20IndexFlatIP-005571)
![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--small--en--v1.5-FF9D00)
![Tests](https://img.shields.io/badge/Tests-46%20Passed-2EA44F)
![Ruff](https://img.shields.io/badge/Lint-Ruff%20Clean-261230)
![Offline](https://img.shields.io/badge/API%20Cost-%240%20Local%20%2F%20Offline-0D9488)

A production-grade, 100% local **Multi-Strategy RAG Data Ingestion Pipeline** built for **Week 1 of the SelfAttention Generative AI Internship (Dec 13, 2026 – Jan 9, 2027)**.

Data ingestion is the foundation of every Retrieval-Augmented Generation (RAG) system: if documents are extracted noisily or split across broken boundaries, even the strongest LLM cannot recover missing context. This project ingests multi-format documents (`.pdf`, `.md`, `.txt`, `.py`, `.json`), normalizes text, runs **6 chunking strategies** through SHA-256 deduplication, embeds locally with `BAAI/bge-small-en-v1.5` (384-dim), indexes into `faiss.IndexFlatIP`, benchmarks retrieval quality across 24 golden queries, and provides an interactive Streamlit Chunk Inspector.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Corpus<br/>(.pdf, .md, .txt, .py, .json)"] --> B["Format Loaders & Cleaner<br/>(NFKC, CRLF, Page Provenance)"]
    B --> C{"6 Chunking Strategies<br/>(~500-char Target Budget)"}
    C --> D["SHA-256 Deduplication<br/>& Deterministic UUID5 IDs"]
    D --> E["Local Dense Embedder<br/>(BAAI/bge-small-en-v1.5, 384d)"]
    E --> F["FAISS IndexFlatIP + Metadata<br/>(index.faiss, chunks.jsonl, parents.jsonl, manifest.json)"]
    F --> G["Automated Eval & Charts<br/>(Hit@k, Recall@5, MRR, NDCG@5)"]
    F --> H["Streamlit Inspector & CLI<br/>(app.py / rag-ingest)"]
    F --> I["Week 2–4 Pipelines<br/>(Hybrid BM25, Reranking, Agents)"]
```

---

## Six Chunking Strategies Compared

All strategies are configured around a fair **~500-character** base budget (with ~15% overlap where applicable), except **Hierarchical**, which indexes focused **275-character child chunks** linked to **1,100-character parent blocks** via `parent_id`.

| Strategy | ELI5 Analogy | How It Works | Pros | Cons | Best Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fixed_size` | Cutting a loaf of bread with a ruler every 5 inches | Slices text strictly by character count (or BPE token count via `tiktoken`). | Fastest logic, completely predictable chunk sizes. | Cuts mid-sentence frequently (64.3% break rate in our benchmark). | Uniform raw logs or fixed-width telemetry streams. |
| `recursive` | Cutting at chapter breaks first, then paragraphs, then sentences | Tries `\n\n`, then `\n`, then `. `, then spaces (`RecursiveCharacterTextSplitter`). | Strong general-purpose baseline with low engineering complexity. | Ignores semantic topic shifts and code/heading hierarchy. | General mixed prose when format parsers aren't needed. |
| `sentence_window` | Reading a whole paragraph and bookmarking the sentences before and after | Packs complete sentences up to budget and stores `window_before` / `window_after` neighbors. | Near-zero broken sentences (3.2%); highest **Hit@1 (0.917)** & **MRR (0.931)**. | Chunk lengths vary by sentence length; slightly larger metadata footprint. | Incident postmortems, narrative docs, Q&A precision search. |
| `structure_aware` | Following a book's table of contents and code blocks | Splits Markdown headers + **mandatory 2nd-pass bounded splitter**, PDF pages, Python AST defs/classes, and JSON items. | Preserves `heading_path` & PDF `page_number`; strong **Hit@5 (0.958)**. | Requires per-format adapters; short sections yield small tail chunks. | Technical docs, Markdown runbooks, Python codebases, PDFs. |
| `semantic` | Starting a new index card only when the topic actually changes | Embeds every sentence, measures consecutive cosine similarity, splits below the 20th percentile. | **0.0%** mid-sentence breaks; smallest index (114.5 KB); high Recall@5 (0.875). | Slowest ingestion (6.94s vs ~2.2s); larger merged chunks dilute Hit@1 (0.708). | Long multi-topic essays or transcripts with sharp topic shifts. |
| `hierarchical` | Searching an index card, then pulling out the whole book page | Indexes small 275-char child chunks in FAISS; resolves `parent_id` to 1,100-char blocks in `parents.jsonl`. | Highest **NDCG@5 (0.861)** & **Recall@5 (0.882)**; sharp match + rich context. | Largest disk footprint (319.6 KB) and extra parent lookup step. | Dense manuals, compliance specs, multi-sentence policy lookups. |

---

## Real Benchmark Results (24 Golden Queries)

Generated directly from `artifacts/reports/results.csv` using `BAAI/bge-small-en-v1.5` (384-dim L2-normalized vectors) across the 6-document multi-format corpus (`handbook_rag_architecture.pdf`, `cloud_security_policy.md`, `api_engineering_guide.md`, `ml_ops_incident_postmortem.txt`, `sample_retriever_module.py`, `faq_knowledge_base.json`).

- **Relevance Rule:** A retrieved item counts as relevant when `source_file == expected_source` AND at least 50% of the question's ground-truth `expected_substrings` appear in the text.
- **Transparency for `hierarchical`:** Reported in both `parent_resolved` mode (unique resolved parent blocks via `parent_id`, matching production `ParentDocumentRetriever` behavior) and `child_only` mode (raw 275-char child chunks without parent expansion).

| Strategy | Mode | Chunks | Mean Chars | Break Rate | Ingest (s) | Index (KB) | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_size` | standard | 56 | 485.5 | 64.3% | 2.469 | 138.8 | 0.750 | 0.875 | 0.958 | 0.796 | 0.815 | 0.739 | 23.43 |
| `recursive` | standard | 70 | 344.9 | 24.3% | 2.172 | 161.2 | 0.792 | 0.917 | 0.958 | 0.823 | 0.858 | 0.781 | 23.62 |
| **`sentence_window`** | standard | 62 | 386.9 | 3.2% | 2.179 | 175.6 | **0.917** | **0.958** | **0.958** | 0.833 | **0.931** | 0.830 | 25.79 |
| `structure_aware` | standard | 70 | 334.3 | 24.3% | 2.195 | 163.6 | 0.833 | 0.917 | 0.958 | 0.799 | 0.872 | 0.774 | 23.66 |
| `semantic` | standard | 45 | 521.2 | **0.0%** | 6.939 | **114.5** | 0.708 | 0.875 | 0.958 | 0.875 | 0.812 | 0.783 | 23.58 |
| **`hierarchical`** | `parent_resolved` | 128 (+28 parents) | 186.8 | 28.9% | 2.330 | 319.6 | 0.875 | **0.958** | **0.958** | **0.882** | 0.910 | **0.861** | 24.11 |
| `hierarchical` | `child_only` | 128 (+28 parents) | 186.8 | 28.9% | 2.330 | 319.6 | 0.750 | 0.875 | 0.917 | 0.792 | 0.816 | 0.752 | 24.90 |

### Metrics Guide
- **Hit@k (Hit Rate at k):** Fraction of queries where at least one relevant chunk appears in the top *k* results.
- **Recall@5:** Fraction of all relevant items in that index surfaced inside the top 5 results.
- **MRR (Mean Reciprocal Rank):** Average of `1 / rank_of_first_relevant_result` across all queries (rewards putting the answer at Rank #1).
- **NDCG@5 (Normalized Discounted Cumulative Gain):** Measures ranking quality across all top 5 positions, giving higher credit when multiple relevant chunks appear near the top.
- **Break Rate:** Percentage of prose chunks starting mid-sentence (lowercase) or ending without a valid sentence/code/table terminator.

### Recursive Chunk-Size & Overlap Ablation (`artifacts/reports/ablation.csv`)

| Chunk Size | Overlap | Chunks | Mean Chars | Break Rate | Ingest (s) | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0 | 136 | 169.8 | 31.6% | 2.133 | 0.750 | 0.875 | 0.917 | 0.806 | 0.823 | 0.766 | 25.60 |
| 256 | 40 | 138 | 172.0 | 31.9% | 2.246 | 0.750 | 0.875 | 0.917 | 0.781 | 0.823 | 0.746 | 24.77 |
| 512 | 0 | 68 | 342.4 | 23.5% | 2.098 | 0.750 | 0.917 | 0.958 | 0.816 | 0.844 | 0.769 | 24.57 |
| 512 | 75 | 68 | 351.2 | 25.0% | 2.108 | 0.792 | 0.917 | 0.958 | 0.826 | 0.858 | 0.784 | 23.75 |
| 1024 | 150 | 30 | 804.3 | 10.0% | 2.752 | 0.833 | 0.875 | 0.958 | 0.826 | 0.875 | 0.806 | 24.20 |

---

## Visual Benchmark Analysis

![Retrieval Metrics Comparison](docs/images/retrieval_metrics_comparison.png)

![Chunk Distribution and Boundary Quality](docs/images/chunk_distribution_and_breaks.png)

![Recursive Ablation Curve](docs/images/recursive_ablation_curve.png)

---

## Quickstart

### 1. Windows 11 (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Launch the interactive Streamlit Chunk Inspector immediately (indexes are pre-built!)
streamlit run app.py
```

### 2. Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

streamlit run app.py
```

### 3. CLI Commands (`rag-ingest` or `python -m rag_ingestion.cli`)

```powershell
# 1. Regenerate the multi-format sample corpus & 24 golden eval questions
python -m rag_ingestion.cli generate-corpus

# 2. Ingest all 6 strategies into artifacts/indexes/
python -m rag_ingestion.cli ingest --strategy all

# 3. Run full benchmark + recursive ablation + charts
python -m rag_ingestion.cli benchmark

# 4. Query any strategy index with provenance metadata
python -m rag_ingestion.cli query "How long are Security Audit Logs retained?" --strategy sentence_window --top-k 3

# 5. Inspect stored chunks and metadata
python -m rag_ingestion.cli inspect --strategy structure_aware --limit 5
```

### 4. Tests & Linting

```powershell
ruff check .
pytest -v
```

---

## Engineering Trade-offs & Production Upgrades

1. **Why `sentence_window` and `hierarchical` won:** `sentence_window` achieved the highest **Hit@1 (0.917)** and **MRR (0.931)** because complete sentences keep factual qualifiers intact inside focused ~387-char embeddings. `hierarchical` (`parent_resolved`) achieved the highest **NDCG@5 (0.861)** and **Recall@5 (0.882)**—jumping dramatically over `child_only` (0.752 NDCG@5)—because 275-char child chunks sharpen vector matching while 1,100-char parent blocks supply the complete multi-sentence answer.
2. **Why `semantic` did not sweep every metric:** Embedding every sentence triples ingestion time (6.94s vs ~2.2s), and merging related sentences up to 742 chars lowers single-fact Hit@1 (0.708) on dense technical specs and tables even though it reaches 0.0% sentence breaks.
3. **Why `MarkdownHeaderTextSplitter` needs a 2nd-pass splitter:** LangChain's header splitter ignores character limits; without a bounded `RecursiveCharacterTextSplitter` second pass, long sections exceed `BAAI/bge-small-en-v1.5`'s 512-token context limit and silently truncate.
4. **PDF Extraction Upgrade Path:** Week 1 uses pure-Python `pypdf` for fast local execution (`PDFLoader`), while `DoclingPDFAdapterStub` in `src/rag_ingestion/loaders/pdf_loader.py` provides a clean plug-in seam for Docling layout/table-to-Markdown parsing when handling complex multi-column PDFs.
5. **Local Model Choice:** `BAAI/bge-small-en-v1.5` (384-dim, ~133 MB) runs 100% locally on CPU with zero paid API keys; switching models only requires `--model <name>` and re-ingesting.
6. **Note on Index Commits:** All 6 persisted `artifacts/indexes/` directories total **1.05 MB**, so they are included in Git for instant Streamlit inspection on clone.

---

## Week 1 → Week 4 Internship Roadmap

This repository is structured so Weeks 2–4 build cleanly on top of `artifacts/indexes/<strategy>/manifest.json` without breaking Week 1 contracts:

- **Week 1 (Current):** Multi-format loaders, cleaner, 6 chunkers, SHA-256 dedup, local embeddings, FAISS `IndexFlatIP`, benchmark & ablation, Streamlit Chunk Inspector.
- **Week 2 (Dec 20–26 — Data Retrieval Pipelines):** Load `manifest.json` + `index.faiss` + `chunks.jsonl`, add BM25 sparse + dense Reciprocal Rank Fusion (RRF), metadata filtering (`page_number`, `heading_path`), and Cross-Encoder reranking.
- **Week 3 (Dec 27–Jan 2 — Single Agent with Tools):** Wrap Week 2 retrievers and parent resolvers as typed agent tools with citation verification.
- **Week 4 (Jan 3–Jan 9 — Multi-Agent Orchestration):** Coordinate planner, retriever, and grounded answer-synthesis agents over the shared schemas.


---

## Week 2: Data Retrieval Pipelines (`src/rag_ingestion/retrieval/`)

### Retrieval Architecture

```mermaid
flowchart LR
    Q["User Query + MetadataFilter"] --> D["DenseRetriever<br/>(FAISS IndexFlatIP)"]
    Q --> B["BM25Retriever<br/>(BM25Okapi + snake_case tokens)"]
    D --> H["HybridRetriever<br/>(RRF k=60 or Weighted Alpha)"]
    B --> H
    D --> M["MMRRetriever<br/>(Diversity lambda)"]
    H --> R["CrossEncoderReranker<br/>(ms-marco-MiniLM-L-6-v2, CPU)"]
    M --> C["ContextResolver<br/>(Parent-Child & Sentence Window)"]
    R --> C
    H --> C
```

### Supported Retrieval Strategies & Configuration (`RetrievalConfig`)
- **`dense`**: Exact cosine similarity via `FAISS IndexFlatIP` with `MetadataFilter` support and `index.reconstruct()` vector reuse.
- **`bm25`**: Pure-Python lexical `BM25Okapi` (`rank-bm25`) with identifier-preserving tokenization (e.g., `FILE_LIMIT_EXCEEDED` emits both full token and sub-tokens).
- **`hybrid`**: Combines Dense + BM25 via **Reciprocal Rank Fusion (`rrf`, `rrf_k=60`)** or **min-max `weighted` fusion** controlled by `alpha` (`[0.0, 1.0]`, default `0.5`), with automatic single-backend failover if one backend raises.
- **`mmr`**: Maximal Marginal Relevance balancing query relevance vs. inter-chunk redundancy via `mmr_lambda` (`[0.0, 1.0]`, default `0.5`).
- **`rerank`**: Two-stage `RerankRetriever` pairing a fast first-stage retriever with `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU, cached in-process).
- **Context Expansion (`ContextResolver`)**: Resolves `parent_id` to `parents.jsonl` with parent-level deduplication (`resolve_parents=True`) and expands `window_before` / `window_after` neighbors (`expand_sentence_window=True`).

### Real Retrieval Benchmark (`artifacts/reports/retrieval_results.csv`)
Evaluated on the `sentence_window` index using 24 golden queries, `BAAI/bge-small-en-v1.5`, `top_k=5`, `candidate_k=20`, `alpha=0.5`, and `mmr_lambda=0.5`. The published comparison evaluates Dense, BM25, Hybrid RRF, Hybrid Weighted, and MMR. Cross-Encoder reranking is implemented and independently tested, including actual inference, but is not included in this published benchmark comparison; no reranking benchmark metrics are claimed here.

| Retrieval Strategy | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | **0.917** | **0.958** | 0.958 | 0.833 | 0.931 | 0.830 | 26.43 |
| `bm25` | 0.875 | **0.958** | 0.958 | 0.806 | 0.917 | 0.804 | **0.21** |
| **`hybrid_rrf`** | 0.875 | **0.958** | 0.958 | **0.875** | 0.917 | **0.845** | 17.35 |
| `hybrid_weighted` | 0.875 | **0.958** | 0.958 | 0.840 | 0.917 | 0.828 | 17.92 |
| **`mmr`** | **0.917** | 0.917 | **1.000** | 0.778 | **0.935** | 0.779 | 34.17 |

![Week 2 Retrieval Pipelines Comparison](docs/images/retrieval_pipeline_comparison.png)

> **Cross-Encoder model setup:** On first use, the `cross-encoder/ms-marco-MiniLM-L-6-v2` model may need to be downloaded and cached locally. Subsequent use reuses the cached model. Cross-Encoder reranking works independently of the five-strategy published benchmark comparison described above.

### Week 2 CLI & Python API Examples

```powershell
# Hybrid RRF search with metadata filtering
python -m rag_ingestion.cli retrieve "What error code is returned when a PDF exceeds 100 MB?" --retriever hybrid --fusion rrf --index-strategy sentence_window --top-k 3

# Cross-Encoder reranking
python -m rag_ingestion.cli retrieve "Your question" --retriever rerank --top-k 5

# Run the published Week 2 retrieval benchmark comparison (five strategies; no reranking metrics)
python -m rag_ingestion.cli eval-retrieval --index-strategy sentence_window --no-reranker
```

The `retrieve` command supports all five strategies: `dense`, `bm25`, `hybrid`, `mmr`, and `rerank`. The published `eval-retrieval` comparison includes Dense, BM25, Hybrid RRF, Hybrid Weighted, and MMR; Cross-Encoder inference is implemented and tested separately.

```python
from pathlib import Path
from rag_ingestion.config import EmbeddingConfig, RetrievalConfig
from rag_ingestion.embeddings import create_embedder
from rag_ingestion.retrieval import ContextResolver, create_default_retriever_registry
from rag_ingestion.schemas import MetadataFilter
from rag_ingestion.vectorstore import FAISSVectorStore

store = FAISSVectorStore.load(Path("artifacts/indexes/sentence_window"))
embedder = create_embedder(EmbeddingConfig(model_name=store.manifest.embedding_model))
registry = create_default_retriever_registry(store=store, embedder=embedder, config=RetrievalConfig())

hits = registry.create("hybrid").retrieve(
    "Security audit logs retention",
    top_k=3,
    filters=MetadataFilter(source_file="cloud_security_policy.md"),
)
resolved = ContextResolver(parents=store.parents).resolve_hits(hits, expand_sentence_window=True)
```
