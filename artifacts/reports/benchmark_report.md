# Week 1 RAG Data Ingestion Benchmark Report

- **Generated (UTC):** 2026-12-17T15:16:25.003282+00:00
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Golden Eval Queries:** 24
- **Relevance Rule:** `source_file == expected_source` AND `>= 50%` of `expected_substrings` matched
- **Best Strategy (MRR):** `sentence_window`
- **Best Strategy (NDCG@5):** `hierarchical`

## Strategy Comparison

| Strategy | Mode | Chunks | Mean Chars | Break Rate | Ingest (s) | Index (KB) | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_size` | standard | 56 | 485.5 | 64.3% | 2.469 | 138.8 | 0.750 | 0.875 | 0.958 | 0.796 | 0.815 | 0.739 | 23.43 |
| `recursive` | standard | 70 | 344.9 | 24.3% | 2.172 | 161.2 | 0.792 | 0.917 | 0.958 | 0.823 | 0.858 | 0.781 | 23.62 |
| `sentence_window` | standard | 62 | 386.9 | 3.2% | 2.179 | 175.6 | 0.917 | 0.958 | 0.958 | 0.833 | 0.931 | 0.830 | 25.79 |
| `structure_aware` | standard | 70 | 334.3 | 24.3% | 2.195 | 163.6 | 0.833 | 0.917 | 0.958 | 0.799 | 0.872 | 0.774 | 23.66 |
| `semantic` | standard | 45 | 521.2 | 0.0% | 6.939 | 114.5 | 0.708 | 0.875 | 0.958 | 0.875 | 0.812 | 0.783 | 23.58 |
| `hierarchical` | parent_resolved | 128 | 186.8 | 28.9% | 2.330 | 319.6 | 0.875 | 0.958 | 0.958 | 0.882 | 0.910 | 0.861 | 24.11 |
| `hierarchical` | child_only | 128 | 186.8 | 28.9% | 2.330 | 319.6 | 0.750 | 0.875 | 0.917 | 0.792 | 0.816 | 0.752 | 24.90 |

## Recursive Chunk-Size & Overlap Ablation

| Chunk Size | Overlap | Chunks | Mean Chars | Break Rate | Ingest (s) | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Latency (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0 | 136 | 169.8 | 31.6% | 2.133 | 0.750 | 0.875 | 0.917 | 0.806 | 0.823 | 0.766 | 25.60 |
| 256 | 40 | 138 | 172.0 | 31.9% | 2.246 | 0.750 | 0.875 | 0.917 | 0.781 | 0.823 | 0.746 | 24.77 |
| 512 | 0 | 68 | 342.4 | 23.5% | 2.098 | 0.750 | 0.917 | 0.958 | 0.816 | 0.844 | 0.769 | 24.57 |
| 512 | 75 | 68 | 351.2 | 25.0% | 2.108 | 0.792 | 0.917 | 0.958 | 0.826 | 0.858 | 0.784 | 23.75 |
| 1024 | 150 | 30 | 804.3 | 10.0% | 2.752 | 0.833 | 0.875 | 0.958 | 0.826 | 0.875 | 0.806 | 24.20 |
