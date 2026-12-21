# Week 2 Retrieval Pipeline Benchmark Report

- **Index Strategy:** `sentence_window`
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Golden Queries:** 24
- **Best Retrieval Strategy (MRR):** `mmr`
- **Best Retrieval Strategy (NDCG@5):** `hybrid_rrf`

| Retrieval Strategy | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.917 | 0.958 | 0.958 | 0.833 | 0.931 | 0.830 | 26.43 |
| `bm25` | 0.875 | 0.958 | 0.958 | 0.806 | 0.917 | 0.804 | 0.21 |
| `hybrid_rrf` | 0.875 | 0.958 | 0.958 | 0.875 | 0.917 | 0.845 | 17.35 |
| `hybrid_weighted` | 0.875 | 0.958 | 0.958 | 0.840 | 0.917 | 0.828 | 17.92 |
| `mmr` | 0.917 | 0.917 | 1.000 | 0.778 | 0.935 | 0.779 | 34.17 |
