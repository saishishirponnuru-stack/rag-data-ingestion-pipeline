# Week 1 Interview Study Guide — ELI5 Edition (Dec 19, 2026)

**Topic:** *RAG Data Ingestion Pipeline with Different Chunking Strategies*  
**Goal:** Help you explain every piece of this project calmly, clearly, and honestly—even if you are brand new to AI engineering.

---

## 1. Plain-English ("Explain Like I'm 5") Concept Glossary

### RAG (Retrieval-Augmented Generation)
Imagine taking an **open-book exam** instead of a closed-book exam. An LLM on its own only knows what it memorized during training (closed-book). **RAG** gives the AI a searchable filing cabinet of *your* up-to-date documents so it looks up the exact page first before answering.

### Ingestion Pipeline
Before you can search a library, a librarian has to unpack boxes of books, fix torn pages, split chapters onto index cards, throw away duplicate cards, and file them in drawers. That preparation step—*before* any user asks a question—is the **Data Ingestion Pipeline**.

### Tokens
Computers don't read words the way humans do; they chop text into small word pieces called **tokens** (roughly 3/4 of an English word on average). Our embedding model `BAAI/bge-small-en-v1.5` can read at most **512 tokens** at once—anything longer gets chopped off silently!

### Chunking
If you feed an entire 50-page PDF into search as one giant blob, the search engine can't tell *which* paragraph answers a question. **Chunking** splits big documents into bite-sized pieces (around 350–500 characters in our project) so each piece focuses on one clear idea.

### Overlap
If a sentence crosses a page boundary, cutting strictly at the edge breaks the thought in half. **Overlap** (e.g., 75 characters, ~15%) repeats the tail of Chunk 1 at the start of Chunk 2—like overlapping roof shingles so no rain leaks through the seam.

### Metadata (Provenance)
Metadata is the sticky note on each index card telling you *where* it came from: `source_file`, `page_number`, `heading_path` (like `"Security Policy > Data Retention"`), `char_start`, `char_end`, and `content_hash`. Without metadata, the AI can't cite its sources!

### Embeddings & Vectors
An **embedding model** turns text into a list of numbers called a **vector** (384 numbers for `bge-small-en-v1.5`). Think of it like GPS coordinates for *meaning*: sentences with similar meanings ("90 days log retention" and "how long are audit logs stored?") land right next to each other on the map.

### Cosine Similarity
How do we measure if two vectors are close on that meaning map? **Cosine similarity** measures the angle between two arrows (`1.0` = pointing in the exact same direction / identical meaning, `0.0` = completely unrelated). Because our vectors are L2-normalized (length = 1), exact dot product (`IndexFlatIP`) equals cosine similarity.

### FAISS (`IndexFlatIP`)
**FAISS** (Facebook AI Similarity Search) is a fast C++ library that stores all our chunk vectors and finds the closest top-*k* matches to a user's question in ~24 milliseconds locally—no cloud vector database or API key needed.

### Semantic Chunking
Instead of cutting every 500 characters with a ruler, **Semantic Chunking** turns every sentence into a vector and compares adjacent sentences. Whenever the similarity score suddenly drops (below the 20th percentile in our code), it detects a topic change and starts a new chunk.

### Parent-Child (Hierarchical) Chunking
Think of a textbook's index at the back of the book vs. the full chapter:
- **Small child chunk (275 chars):** Super focused vector so search finds the exact fact easily.
- **Large parent block (1,100 chars):** Stored in `parents.jsonl` and linked via `parent_id`, so once the child matches, we hand the LLM the full surrounding paragraph!

### Evaluation Metrics (How We Score Our Pipeline)
- **Hit@k (Hit Rate@1, @3, @5):** Did the right answer appear *anywhere* in the top 1, 3, or 5 results? (Like "Did the right book show up on page 1 of Google?")
- **Recall@5:** Out of *all* relevant chunks in the index for that question, what percentage did we find in the top 5?
- **MRR (Mean Reciprocal Rank):** How high up was the *first* right answer? Rank 1 = `1.0`, Rank 2 = `0.5`, Rank 3 = `0.33`.
- **NDCG@5:** Rewards putting *all* relevant chunks near the very top (Rank 1–2) instead of burying them at Rank 4–5.

---

## 2. Two-Minute Spoken Demo Script ("Walk Me Through Your Project")

> "For Week 1, I built a 100% local, modular RAG data ingestion pipeline in Python 3.12 with zero paid API keys.
>
> First, my loader layer ingests five real formats—`.pdf`, `.md`, `.txt`, `.py`, and `.json`—normalizes Unicode and line endings, and preserves provenance like PDF `page_number`.
>
> Next, I implemented six chunking strategies around a comparable ~500-character budget so the comparison is fair: Fixed-Size, Recursive Character, Sentence-Window, Structure-Aware, Semantic, and Parent-Child Hierarchical. After chunking, every chunk gets a deterministic UUID5 ID and a SHA-256 `content_hash` to strip duplicates before embedding locally with `BAAI/bge-small-en-v1.5` into FAISS `IndexFlatIP`.
>
> To evaluate them without guessing, I built a 24-question golden benchmark grounded in exact corpus facts. On our real run, **`sentence_window` won on MRR (`0.931`) and Hit@1 (`0.917`)** while cutting mid-sentence breaks from `64.3%` in Fixed-Size down to `3.2%`. Meanwhile, **`hierarchical` (with parent resolution) won on NDCG@5 (`0.861`) and Recall@5 (`0.882`)**—improving sharply over its `child_only` score (`0.752` NDCG@5), which proves why expanding child hits to `parents.jsonl` works.
>
> Finally, I packaged everything with a Typer CLI, 27 automated `pytest` tests, Ruff linting, and a Streamlit inspector app where you can compare chunk boundaries and search all six indexes live."

---

## 3. 15 Realistic Interview Questions & Honest Answers

### Basic Questions
1. **Why does chunking matter so much in RAG?**
   Chunks that are too big mix unrelated topics and dilute the embedding vector; chunks that are too small lose context and cut off key qualifiers. Good chunking directly controls Hit@1 and MRR.
2. **What is the difference between `fixed_size` and `recursive` chunking?**
   `fixed_size` cuts blindly at a character or token limit (`64.3%` broken sentences in our benchmark). `recursive` tries natural boundaries first (`\n\n`, then `\n`, then `. `, then spaces), dropping break rate to `24.3%` and lifting MRR from `0.815` to `0.858`.
3. **Why did you choose `BAAI/bge-small-en-v1.5`?**
   It is free, open-weight, ~133 MB, outputs compact 384-dimensional vectors, runs fast on CPU (~2.2s ingestion for our corpus, ~24ms query latency), and requires zero paid API keys.
4. **Why use `faiss.IndexFlatIP` instead of L2 distance?**
   When embedding vectors are L2-normalized (`normalize_embeddings=True`), inner product (`IP`) is mathematically identical to cosine similarity, which is standard for dense text embeddings.
5. **What metadata do you store on every chunk and why?**
   `doc_id`, `chunk_id`, `strategy`, `source_file`, `file_type`, `page_number`, `heading_path`, `char_start`/`char_end`, `token_count`, `parent_id`, `window_before`/`window_after`, and `content_hash`. This supports citations, deduplication, and Week 2 metadata filtering.

### Intermediate Questions
6. **Why does `MarkdownHeaderTextSplitter` need a second splitter?**
   `MarkdownHeaderTextSplitter` splits *only* on headers (`#`, `##`, `###`) and has no `chunk_size` limit. A huge section under one header would exceed our embedding model's 512-token limit and get truncated, so we always pass its output through a bounded `RecursiveCharacterTextSplitter` while keeping `heading_path`.
7. **How did you implement Semantic Chunking without `langchain-experimental`?**
   We split documents into sentences, embed each sentence with our local embedder, compute cosine similarity between consecutive sentences, and start a new chunk whenever similarity drops below the 20th percentile (guarded by `min_chunk_chars=140` and `max_chunk_chars=750`).
8. **How does Parent-Child (`hierarchical`) retrieval work in your code?**
   `HierarchicalChunker` creates 1,100-char parent chunks (`parents.jsonl`) and 275-char child chunks (`chunks.jsonl`) linked by `parent_id`. FAISS indexes only the small child chunks; at query time, hits resolve their `parent_id` back to the full parent block.
9. **How do you prevent duplicate text from wasting top-*k* slots?**
   Before indexing, `deduplicate_chunks` computes a SHA-256 hash over whitespace-normalized text (`content_hash`) and keeps only the first occurrence (e.g., removing 1 duplicate in `hierarchical`) while pruning unreferenced parents.
10. **What did your Recursive chunk-size ablation teach you?**
    Testing `(256, 0)`, `(256, 40)`, `(512, 0)`, `(512, 75)`, and `(1024, 150)` showed MRR rising from `0.823` (256 chars, 136 chunks) → `0.858` (512/75, 68 chunks) → `0.875` (1024/150, 30 chunks), while break rate fell from `31.6%` to `10.0%`. Bigger chunks kept multi-sentence facts together as long as they stayed well below `bge-small-en-v1.5`'s 512-token limit.

### Trap & Trade-Off Questions
11. **Why didn't Semantic Chunking beat everything if it sounds the smartest?**
    Three honest reasons from our benchmark: (a) it was ~3x slower to ingest (`6.94s` vs `2.18s`) because every sentence is embedded; (b) merging sentences created larger chunks (`521.2` mean chars, up to `742`), which diluted single-fact Hit@1 (`0.708` vs `0.917` for `sentence_window`); and (c) consecutive sentence similarity drops don't match code or Markdown tables cleanly.
12. **Wait—isn't evaluating `hierarchical` with `parent_resolved` unfair because the parent is bigger?**
    That's why we transparently report **both** `parent_resolved` (`NDCG@5 = 0.861`, `MRR = 0.910`) AND `child_only` (`NDCG@5 = 0.752`, `MRR = 0.816`) in `results.csv`, deduplicating unique `parent_id`s in `parent_resolved` so multiple children of the same parent don't inflate top-5 counts. Even in `child_only` mode, `hierarchical` still gets `0.816` MRR, and `sentence_window` (`~387` chars) actually beat it on MRR (`0.931`)!
13. **How did you avoid fake benchmarks or subjective LLM-as-a-judge bias?**
    Every question in `eval_dataset.json` checks two deterministic rules: exact `source_file == expected_source` AND at least 50% of exact ground-truth substrings (`expected_substrings`) appearing in the retrieved text. Zero LLM judges, zero guesswork.
14. **How do your unit tests run fast in CI without downloading PyTorch weights?**
    We created `FakeEmbedder` implementing the same `BaseEmbedder` protocol using deterministic SHA-256 hashed n-grams. All 27 `pytest` checks run in ~6.5 seconds offline, while real benchmarks use `SentenceTransformerEmbedder`.
15. **How will Week 2 (Retrieval Pipelines) build on this without rewriting Week 1?**
    Week 2 loads each strategy's `manifest.json`, `index.faiss`, `chunks.jsonl`, and `parents.jsonl` directly—checking `embedding_model` compatibility from the manifest—and adds BM25 + dense RRF fusion and Cross-Encoder reranking on top.

---

## 4. Five-Step Live Demo Checklist (`streamlit run app.py`)

1. **Before the call:** Activate `.venv` (`.\.venv\Scripts\Activate.ps1`) and run `streamlit run app.py` so the browser tab is already open.
2. **Tab 1 — Benchmark Results:** Point out the winner callout (`sentence_window` MRR `0.931`, `hierarchical` NDCG@5 `0.861`) and scroll briefly to the 3 Matplotlib charts.
3. **Tab 2 — Chunk Boundary Viewer:** Select `ml_ops_incident_postmortem.txt` and compare `fixed_size` vs `sentence_window` side by side to visually show mid-sentence cuts vs clean sentence boundaries + neighbor windows.
4. **Tab 2 (Bonus):** Switch source to `sample_retriever_module.py` and select `structure_aware` to show Python AST `heading_path` (`def cosine_similarity`, `class ContextBudgetAssembler`).
5. **Tab 3 — Live Search Sandbox:** Pick a golden question (e.g., Q05 about Security Audit Logs or Q16 about `MarkdownHeaderTextSplitter`), keep *Resolve Hierarchical Parents* checked, and show all 6 strategies returning ranked hits + scores side by side.
