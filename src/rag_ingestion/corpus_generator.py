"""Reproducible multi-format technical corpus and golden evaluation dataset generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fpdf import FPDF

from rag_ingestion.config import IngestionConfig


def _build_pdf_handbook(output_path: Path) -> None:
    """Create a multi-page technical PDF handbook using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    sections: list[tuple[str, list[str]]] = [
        (
            "1. Enterprise RAG Platform Architecture Overview",
            [
                "AtlasRAG is an internal retrieval-augmented generation platform designed for "
                "high-accuracy technical documentation search across engineering, security, and "
                "operations teams. Every document ingested into AtlasRAG passes through a "
                "five-stage pipeline: format-specific extraction, Unicode NFKC normalization, "
                "deterministic chunking, SHA-256 deduplication, and dense vector indexing.",
                "The production ingestion SLA guarantees that standard batch updates under 500 MB "
                "complete within 12 minutes on CPU-only worker nodes. The default embedding model "
                "for English technical prose is BAAI/bge-small-en-v1.5, which outputs 384-dimensional "
                "L2-normalized vectors. Using inner-product search on normalized vectors makes FAISS "
                "IndexFlatIP mathematically identical to exact cosine similarity.",
                "Key System Targets:\n"
                "- Ingestion throughput target: 1,400 chunks per second during batch indexing.\n"
                "- Query p95 embedding plus FAISS lookup latency: under 28 milliseconds at 100k vectors.\n"
                "- Provenance requirement: 100% of indexed chunks must retain source_file, char_start, "
                "char_end, and content_hash metadata.",
            ],
        ),
        (
            "2. Document Ingestion & Normalization Standards",
            [
                "Raw enterprise files arrive with inconsistent line endings (CRLF vs LF), smart "
                "quotes, zero-width space characters, and repetitive PDF page footers. Before "
                "any splitter runs, the cleaner module normalizes text to Unicode NFKC, strips "
                "zero-width markers, standardizes punctuation, and removes isolated page numbers.",
                "For paginated PDF files, AtlasRAG tracks exact character offsets for every page "
                "so downstream chunks always retain an accurate 1-based page_number. When teams "
                "upgrade to complex scanned or multi-column financial tables, the optional "
                "DoclingPDFAdapterStub can replace pypdf without changing downstream chunk schemas.",
                "Duplicate boilerplate paragraphs inflate vector indexes and waste top-k retrieval "
                "slots. AtlasRAG computes a SHA-256 digest over whitespace-normalized chunk text "
                "and drops exact repeats deterministically while preserving the first occurrence.",
            ],
        ),
        (
            "3. Chunking Strategy Selection Guide",
            [
                "Choosing the wrong chunk size or boundary strategy is the primary cause of "
                "retrieval failures in RAG systems. Chunks that are too small lose surrounding "
                "qualifiers and preconditions; chunks that are too large dilute the embedding "
                "vector across multiple unrelated topics and lower cosine similarity scores.",
                "AtlasRAG benchmarks six complementary chunkers at a comparable ~500-character "
                "budget: Fixed-Size (500 chars / 75 overlap), Recursive Character (hierarchical "
                "separators), Sentence-Window (complete sentences plus +/-1 neighbor context), "
                "Structure-Aware (Markdown headers + second-pass size cap, PDF pages, Python AST), "
                "Semantic (embedding cosine drop breakpoints at the 20th percentile), and "
                "Hierarchical Parent-Child (275-char indexed children linked to 1,100-char parents).",
                "Remember a critical LangChain pitfall: MarkdownHeaderTextSplitter does not accept "
                "a chunk_size parameter. Always pass its sections through a second-pass bounded "
                "RecursiveCharacterTextSplitter so oversized sections do not exceed model context.",
            ],
        ),
        (
            "4. Vector Indexing & Metadata Provenance",
            [
                "Every AtlasRAG index directory contains four synchronized artifacts: index.faiss "
                "(dense vectors), chunks.jsonl (indexed text + metadata), parents.jsonl (parent "
                "blocks for hierarchical retrieval), and manifest.json (schema version, embedding "
                "model name, vector dimension, and chunking parameters).",
                "In Hierarchical Parent-Child indexing, small child chunks (275 characters) produce "
                "sharp, focused embeddings for pinpointing specific facts like error codes or SLA "
                "numbers. Once a child chunk matches a query, the retriever resolves its parent_id "
                "from parents.jsonl to return the full 1,100-character surrounding explanation.",
                "Week 2 retrieval pipelines load manifest.json first to verify embedding model "
                "compatibility before combining FAISS dense retrieval with BM25 lexical scoring "
                "and cross-encoder reranking.",
            ],
        ),
        (
            "5. Strategy Comparison Matrix & Capacity Planning",
            [
                "The table below summarizes recommended operating ranges validated by internal "
                "engineering benchmarks on multi-format documentation corpora:",
            ],
        ),
        (
            "6. Evaluation Methodology & Governance",
            [
                "AtlasRAG measures ingestion quality alongside retrieval effectiveness. Ingestion "
                "metrics include total chunk count, character length distribution (min, mean, median, "
                "p95, max), mean token count, mid-sentence break rate, ingestion wall time, index "
                "disk footprint in kilobytes, and duplicates removed.",
                "Retrieval quality is evaluated automatically without subjective LLM judges by "
                "verifying both source provenance (source_file == expected_source) and factual "
                "grounding (at least 50% of expected_substrings present). Metrics include Hit@1, "
                "Hit@3, Hit@5, Recall@5, Mean Reciprocal Rank (MRR), and NDCG@5.",
                "Weekly governance audits require every production corpus update to achieve MRR "
                "above 0.70 and Hit@5 above 0.85 on the golden benchmark suite before promoting "
                "the FAISS index snapshot to staging.",
            ],
        ),
    ]

    for title, paragraphs in sections:
        pdf.add_page()
        pdf.set_font("Helvetica", style="B", size=15)
        pdf.multi_cell(0, 9, title)
        pdf.ln(3)
        pdf.set_font("Helvetica", size=11)
        for para in paragraphs:
            pdf.multi_cell(0, 6.5, para)
            pdf.ln(3)

        if title.startswith("5."):
            headers = ["Strategy", "Target Size", "Best Document Type", "Primary Trade-off"]
            widths = [38, 30, 58, 64]
            pdf.set_font("Helvetica", style="B", size=9.5)
            for h, w in zip(headers, widths, strict=True):
                pdf.cell(w, 8, h, border=1)
            pdf.ln()

            rows = [
                ("Fixed-Size", "500 chars", "Uniform raw logs", "Cuts mid-sentence often"),
                ("Recursive", "500 chars", "General mixed prose", "Ignores semantic shifts"),
                ("Sentence-Window", "500 chars", "Incident narratives", "Variable chunk lengths"),
                ("Structure-Aware", "500 chars", "MD, Python, PDF pages", "Needs format parsers"),
                ("Semantic", "140-750 chars", "Long multi-topic text", "Slowest ingestion time"),
                ("Hierarchical", "275 / 1100", "Dense manuals & specs", "Extra parent storage"),
            ]
            pdf.set_font("Helvetica", size=9)
            for row in rows:
                for val, w in zip(row, widths, strict=True):
                    pdf.cell(w, 8, val, border=1)
                pdf.ln()
            pdf.ln(4)

    pdf.output(str(output_path))


def _cloud_security_markdown() -> str:
    return """# Cloud Security & Data Governance Policy

## 1. Scope and Compliance Baseline
This policy governs all AtlasCloud production workloads, Kubernetes clusters, object storage buckets, and RAG vector indexes operated by engineering teams. All environments must comply with SOC 2 Type II and ISO 27001 controls, enforced automatically via Infrastructure-as-Code policy checks in CI/CD.

Production data classification is divided into four strict tiers: Public, Internal, Confidential, and Restricted PII. Vector embeddings generated from Confidential or Restricted PII documents inherit the exact classification tier of the source document and must never be exported to unencrypted developer laptops.

## 2. Data Retention and Lifecycle Schedules
Retention periods balance auditability against storage minimization and regulatory erasure obligations. Automated lifecycle rules purge expired artifacts daily at 02:00 UTC.

| Data Category | Hot Storage Retention | Archive Retention | Mandatory Deletion Window |
| :--- | :--- | :--- | :--- |
| Application Debug Logs | 14 days | None | Day 15 automatic purge |
| Security Audit Logs | 90 days | 365 days (immutable WORM) | Day 456 cryptographic shred |
| Customer Support Transcripts | 30 days | 180 days | Day 211 anonymized purge |
| Financial Billing Records | 365 days | 7 years | Post-statutory review |
| Temporary Ingestion Staging | 24 hours | None | Hour 25 hard delete |

Any tenant exercising a GDPR Right-to-Erasure request must have both raw source files and derived FAISS vector chunks purged within 72 hours of ticket verification.

## 3. Encryption and Key Management
### 3.1 Encryption at Rest
All persistent volumes, PostgreSQL databases, and object storage buckets must use AES-256-GCM encryption backed by customer-managed KMS keys (CMK). KMS keys rotate automatically every 90 days, and manual emergency key rotation must complete within 4 hours of any suspected compromise.

### 3.2 Encryption in Transit
External ingress endpoints require TLS 1.3 with AEAD cipher suites; legacy TLS 1.0 and TLS 1.1 connections are rejected at the load balancer. Internal service-to-service mesh traffic uses mutual TLS (mTLS) with short-lived SPIFFE certificates rotating every 12 hours.

## 4. Role-Based Access Control (RBAC)
Access follows least-privilege principles with mandatory hardware MFA for production roles:
- `role_viewer`: Read-only access to sanitized dashboards and aggregated telemetry metrics; zero raw payload access.
- `role_ingestor`: Automated service identity permitted to read approved S3 prefixes and write FAISS index snapshots to staging buckets.
- `role_ml_operator`: Can promote validated vector index manifests and trigger model rollbacks; cannot inspect Restricted PII rows.
- `role_sec_admin`: Break-glass security auditor role requiring dual-party approval (`two-person rule`) and 2-hour auto-expiring JIT elevation.

```yaml
rbac_policy:
  enforce_mfa: true
  jit_max_session_minutes: 120
  break_glass_approvers_required: 2
  audit_webhook: "https://sec-siem.internal.atlascloud/v1/events"
```

## 5. Incident Response Service Level Agreements (SLAs)
Security incidents are triaged by severity level with strict notification deadlines:
1. **SEV-1 (Critical Active Breach / Data Exfiltration):** Initial engineering acknowledgement within 15 minutes; executive briefing within 60 minutes; customer security advisory within 24 hours.
2. **SEV-2 (High Vulnerability / Privilege Escalation):** Acknowledgement within 30 minutes; containment patch deployed within 8 hours.
3. **SEV-3 (Medium Misconfiguration):** Acknowledgement within 4 business hours; remediation within 5 business days.

Post-incident reviews must be published in the internal blameless postmortem repository within 48 hours of SEV-1 or SEV-2 resolution.
"""


def _api_engineering_markdown() -> str:
    return """# AtlasRAG API Engineering Guide

## 1. Authentication and Base URL
All production API requests target `https://api.atlasrag.internal/v2` over HTTPS. Clients authenticate using a short-lived Bearer JWT passed in the `Authorization` header alongside a mandatory `X-Request-ID` UUIDv4 correlation header for distributed tracing.

Tokens expire after 3600 seconds (60 minutes). Services should proactively refresh tokens at 80% lifetime (48 minutes) to avoid mid-flight `401 Unauthorized` failures during bulk document ingestion batches.

## 2. Core Ingestion and Search Endpoints
### 2.1 POST /v2/documents/ingest
Submits a batch of cleaned documents for chunking, deduplication, and vector indexing. Maximum payload size per request is 25 MB or 500 documents, whichever limit is reached first.

```json
{
  "collection": "engineering_docs",
  "strategy": "structure_aware",
  "chunk_size": 500,
  "chunk_overlap": 75,
  "deduplicate": true,
  "documents": [
    {
      "source_file": "cloud_security_policy.md",
      "content_type": "text/markdown"
    }
  ]
}
```

Successful requests return `202 Accepted` with an asynchronous `job_id` and estimated completion timestamp.

### 2.2 POST /v2/retrieve
Executes dense cosine similarity search against a named strategy index. Required fields are `query` (string, max 2048 characters) and `top_k` (integer between 1 and 50, default 5). Optional `resolve_parents: true` automatically expands `hierarchical` child hits into full parent blocks.

## 3. Rate Limits and Quota Tiers
Rate limiting uses a distributed Redis token-bucket algorithm partitioned by `X-Tenant-ID`:
- **Free Sandbox Tier:** 60 requests per minute (RPM), burst capacity 15 requests, maximum 10,000 indexed chunks.
- **Standard Team Tier:** 600 requests per minute (RPM), burst capacity 100 requests, maximum 250,000 indexed chunks.
- **Enterprise Dedicated Tier:** 3,000 requests per minute (RPM), burst capacity 500 requests, maximum 5,000,000 indexed chunks.

Every response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` headers. Exceeding the bucket triggers `429 Too Many Requests` with a `Retry-After` header measured in integer seconds.

## 4. Error Codes and Exponential Backoff Retry Formula
| HTTP Status | Error Code | Retryable | Recommended Action |
| :--- | :--- | :--- | :--- |
| 400 | `INVALID_CHUNK_CONFIG` | No | Fix `chunk_overlap >= chunk_size` before resending |
| 401 | `TOKEN_EXPIRED` | Yes (once) | Refresh JWT and replay request immediately |
| 413 | `PAYLOAD_TOO_LARGE` | No | Split batch under 25 MB / 500 documents |
| 429 | `RATE_LIMIT_EXCEEDED` | Yes | Honor `Retry-After` or apply jittered backoff |
| 503 | `INDEX_WARMING` | Yes | Retry with exponential backoff up to 5 attempts |

When `Retry-After` is absent on `503` or transient network errors, clients must implement full-jitter exponential backoff using the exact formula:

`delay_seconds = random.uniform(0, min(cap_seconds, base_seconds * (2 ** attempt)))`

Default production SDK constants are `base_seconds = 0.5`, `cap_seconds = 32.0`, and `max_attempts = 5`. Never use unjittered fixed retries, which create thundering-herd spikes during index warmups.
"""


def _mlops_postmortem_txt() -> str:
    return """INCIDENT POSTMORTEM REPORT: INC-2026-1142
Title: Elevated Vector Search Latency and Stale Chunk Evictions in EU-West Cluster
Severity: SEV-1
Incident Commander: Priya Nair (Principal MLOps Engineer)
Date of Incident: November 18, 2026

EXECUTIVE SUMMARY
On November 18, 2026, between 14:12 UTC and 15:47 UTC (total duration: 95 minutes), the EU-West AtlasRAG retrieval cluster experienced a severe degradation in query p99 latency, spiking from a baseline of 24 ms to 4,850 ms, accompanied by 11.4% HTTP 504 gateway timeouts. Simultaneously, a background re-indexing job triggered by an unthrottled corpus migration wrote chunks generated with a mismatched tokenizer configuration, causing partial context truncation on multi-page PDF lookups. No customer data was lost or leaked during the event, and full service stability was restored at 15:47 UTC.

DETAILED TIMELINE (ALL TIMES UTC)
13:55 UTC: An automated nightly documentation sync detected 1,840 modified Markdown and PDF files from the enterprise knowledge base and queued a bulk ingestion job on worker pool eu-west-ingest-03.
14:04 UTC: A newly merged configuration override accidentally bypassed the 500-character second-pass recursive splitter inside the Markdown ingestion stage, allowing several 9,200-character runbook sections to enter the embedding queue as single oversized chunks.
14:12 UTC: The SentenceTransformer inference pods in eu-west-gpu-02 saturated CPU memory bandwidth while padding oversized 2,048-token batches alongside live query embedding traffic. Monitoring alert P99_LATENCY_BREACH fired at 14:13 UTC.
14:18 UTC: On-call engineer Marcus Vance acknowledged the SEV-1 page within 6 minutes and observed GPU/CPU worker swap thrashing on nodes 07 through 12.
14:27 UTC: Traffic shifting attempted to route 100% of EU-West reads to US-East failover replicas, which initially increased cross-region round-trip latency by 92 ms and triggered connection pool exhaustion in the API gateway.
14:39 UTC: Incident Commander Priya Nair isolated the ingestion queue by scaling eu-west-ingest-03 replicas to zero and flushing the poisoned oversized embedding batch from Redis stream ingest:pending.
14:54 UTC: Live query latency recovered below 45 ms, but QA smoke checks revealed that 14% of freshly promoted PDF chunks lacked page_number metadata because a legacy parser path had been invoked during emergency fallback.
15:21 UTC: Engineering rolled back the ingestion manifest to snapshot snap-20261118-0200 and re-ran full SHA-256 deduplication verification across all 48,210 indexed chunks.
15:47 UTC: All health probes returned green for 15 consecutive minutes and INC-2026-1142 was formally declared resolved.

ROOT CAUSE ANALYSIS
Three contributing factors combined to trigger INC-2026-1142. First, shared inference isolation was missing: batch document ingestion and real-time user query embedding shared the same pod autoscaling group, allowing bulk padding overhead to starve interactive latency. Second, the MarkdownHeaderTextSplitter pipeline lacked a mandatory post-split size guard, violating the invariant that no chunk may exceed 1,000 characters without explicit bounded splitting. Because MarkdownHeaderTextSplitter only splits on header tags and ignores character limits, large narrative sections silently ballooned in token length. Third, the emergency fallback path skipped manifest schema validation before swapping the active FAISS index symlink.

CORRECTIVE AND PREVENTIVE ACTIONS
1. Workload Isolation (Owner: Platform Team, Due Nov 25, 2026): Separate real-time query embedding pods (`pool-query-rt`) from asynchronous batch ingestion workers (`pool-ingest-batch`) with dedicated CPU/memory quotas.
2. Mandatory Second-Pass Size Guard (Owner: Ingestion Team, Due Nov 22, 2026): Enforce a hard schema check rejecting any non-parent chunk exceeding 1,200 characters and require second-pass RecursiveCharacterTextSplitter after MarkdownHeaderTextSplitter.
3. Pre-Promotion Index Audit Gate (Owner: MLOps Team, Due Nov 29, 2026): Require automated validation of manifest.json, non-null PDF page_number provenance, and golden Hit@5 >= 0.85 before any FAISS index swap.
4. Canary Rollout for Re-Indexing (Owner: SRE Team, Due Dec 04, 2026): Route 5% shadow traffic to newly built indexes for 10 minutes before full cutover.
"""


def _sample_retriever_py() -> str:
    return '''"""Reference retrieval helper demonstrating clean Week 2 integration patterns."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

DEFAULT_SIMILARITY_CUTOFF: float = 0.25
MAX_CONTEXT_TOKENS: int = 3072
RECIPROCAL_RANK_CONSTANT_K: int = 60


@dataclass(frozen=True)
class ScoredCandidate:
    """Represents a candidate chunk paired with dense and lexical fusion scores."""

    chunk_id: str
    source_file: str
    text: str
    dense_score: float
    lexical_score: float = 0.0
    fused_score: float = 0.0


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute exact cosine similarity between two 1D vectors safely.

    Returns 0.0 if either vector has near-zero L2 norm to prevent division by zero.
    """
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def reciprocal_rank_fusion(
    ranked_lists: Iterable[list[str]],
    rrf_k: int = RECIPROCAL_RANK_CONSTANT_K,
) -> dict[str, float]:
    """Combine multiple ranked chunk-ID lists using Reciprocal Rank Fusion (RRF).

    Each item at 1-based position r contributes 1 / (rrf_k + r) to its total score.
    Default rrf_k is 60, matching standard Cormack et al. fusion parameters.
    """
    scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank_idx, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank_idx))
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


class ContextBudgetAssembler:
    """Selects top-ranked candidates without exceeding an LLM prompt token budget."""

    def __init__(self, max_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        self.max_tokens = max_tokens

    def select_within_budget(
        self,
        candidates: list[ScoredCandidate],
        token_counts: dict[str, int],
        min_dense_score: float = DEFAULT_SIMILARITY_CUTOFF,
    ) -> list[ScoredCandidate]:
        """Filter weak matches below min_dense_score and pack up to max_tokens."""
        selected: list[ScoredCandidate] = []
        used_tokens = 0
        seen_ids: set[str] = set()

        for cand in candidates:
            if cand.chunk_id in seen_ids:
                continue
            if cand.dense_score < min_dense_score:
                continue
            tokens = token_counts.get(cand.chunk_id, max(1, len(cand.text) // 4))
            if used_tokens + tokens > self.max_tokens:
                continue
            selected.append(cand)
            seen_ids.add(cand.chunk_id)
            used_tokens += tokens
        return selected
'''


def _faq_knowledge_base() -> dict[str, Any]:
    return {
        "knowledge_base_version": "2026.12",
        "product": "AtlasRAG Platform",
        "faqs": [
            {
                "faq_id": "FAQ-001",
                "category": "Billing & Licensing",
                "question": "How is AtlasRAG Enterprise billed for vector storage and queries?",
                "answer": "AtlasRAG Enterprise bills $0.08 per 10,000 indexed chunks per month and includes 2 million free vector queries monthly; overage queries cost $0.15 per 100,000 queries.",
            },
            {
                "faq_id": "FAQ-002",
                "category": "Model Limits",
                "question": "What is the maximum input token limit of BAAI/bge-small-en-v1.5?",
                "answer": "BAAI/bge-small-en-v1.5 has a hard context limit of 512 WordPiece tokens and outputs 384-dimensional embeddings. Inputs exceeding 512 tokens are silently truncated by the transformer tokenizer.",
            },
            {
                "faq_id": "FAQ-003",
                "category": "Deployment",
                "question": "Can the Week 1 ingestion pipeline run completely offline without paid API keys?",
                "answer": "Yes. Once BAAI/bge-small-en-v1.5 is cached locally by HuggingFace (~133 MB), all loading, chunking, embedding, and FAISS indexing runs 100% locally on CPU with zero paid API keys.",
            },
            {
                "faq_id": "FAQ-004",
                "category": "Quotas",
                "question": "What happens if an uploaded PDF exceeds the single-file ingestion limit?",
                "answer": "Files larger than 100 MB or exceeding 2,500 pages are rejected by the synchronous preflight validator with error code FILE_LIMIT_EXCEEDED and must be split or routed to the async batch pipeline.",
            },
            {
                "faq_id": "FAQ-005",
                "category": "Deduplication",
                "question": "How does AtlasRAG prevent identical boilerplate text from polluting top-k results?",
                "answer": "AtlasRAG computes a SHA-256 content_hash over whitespace-normalized chunk text and removes duplicate child chunks before building the FAISS index.",
            },
            {
                "faq_id": "FAQ-006",
                "category": "Hierarchical Retrieval",
                "question": "Why does Hierarchical chunking store separate chunks.jsonl and parents.jsonl files?",
                "answer": "Small 275-character child chunks in chunks.jsonl maximize embedding precision for vector matching, while parents.jsonl stores the full 1,100-character parent context block retrieved via parent_id.",
            },
            {
                "faq_id": "FAQ-007",
                "category": "Deployment",
                "question": "Which FAISS index type is used by default and why?",
                "answer": "AtlasRAG uses faiss.IndexFlatIP on L2-normalized vectors because exact inner product equals exact cosine similarity without approximation loss on corpora under 1 million vectors.",
            },
            {
                "faq_id": "FAQ-008",
                "category": "Security",
                "question": "Are raw documents uploaded to external LLM providers during Week 1 ingestion?",
                "answer": "No. Week 1 ingestion uses local pypdf, AST parsing, local sentence-transformers embeddings, and local FAISS files, keeping all data strictly inside the local workspace.",
            },
            {
                "faq_id": "FAQ-009",
                "category": "Evaluation",
                "question": "Why does Semantic Chunking not always outperform Recursive or Structure-Aware chunking?",
                "answer": "Semantic Chunking depends on consecutive sentence embedding similarity drops, which can merge short headings with adjacent paragraphs or create uneven chunk sizes on structured tables and code.",
            },
            {
                "faq_id": "FAQ-010",
                "category": "Troubleshooting",
                "question": "How do I rebuild FAISS indexes if I switch the embedding model?",
                "answer": "Run python -m rag_ingestion.cli ingest --strategy all --model <new-model-name>. Vector dimensions and embedding spaces differ across models, so existing FAISS indexes must never be mixed across models.",
            },
        ],
    }


def _build_eval_dataset() -> list[dict[str, Any]]:
    """Return 24 golden evaluation questions strictly grounded in the corpus."""
    return [
        {
            "id": "Q01",
            "question": "What is the default embedding model and output vector dimension used by AtlasRAG?",
            "expected_source": "handbook_rag_architecture.pdf",
            "expected_substrings": ["BAAI/bge-small-en-v1.5", "384-dimensional"],
            "question_type": "pdf_factual",
        },
        {
            "id": "Q02",
            "question": "What is the AtlasRAG batch ingestion SLA for updates under 500 MB on CPU nodes?",
            "expected_source": "handbook_rag_architecture.pdf",
            "expected_substrings": ["500 MB", "12 minutes"],
            "question_type": "pdf_factual",
        },
        {
            "id": "Q03",
            "question": "In the PDF comparison table, which strategy is recommended for dense manuals and specs with target size 275 / 1100?",
            "expected_source": "handbook_rag_architecture.pdf",
            "expected_substrings": ["Hierarchical", "275 / 1100", "Dense manuals"],
            "question_type": "pdf_table",
        },
        {
            "id": "Q04",
            "question": "What minimum MRR and Hit@5 thresholds are required during weekly governance audits before promoting a FAISS index?",
            "expected_source": "handbook_rag_architecture.pdf",
            "expected_substrings": ["0.70", "0.85"],
            "question_type": "pdf_factual",
        },
        {
            "id": "Q05",
            "question": "How long are Security Audit Logs retained in hot storage and immutable WORM archive?",
            "expected_source": "cloud_security_policy.md",
            "expected_substrings": ["90 days", "365 days"],
            "question_type": "markdown_table",
        },
        {
            "id": "Q06",
            "question": "Within how many hours must a GDPR Right-to-Erasure request purge raw files and derived FAISS chunks?",
            "expected_source": "cloud_security_policy.md",
            "expected_substrings": ["GDPR", "72 hours"],
            "question_type": "markdown_factual",
        },
        {
            "id": "Q07",
            "question": "How often do customer-managed KMS keys rotate automatically, and what is the emergency rotation deadline?",
            "expected_source": "cloud_security_policy.md",
            "expected_substrings": ["90 days", "4 hours"],
            "question_type": "markdown_multi_sentence",
        },
        {
            "id": "Q08",
            "question": "Which RBAC role requires dual-party approval and 2-hour JIT elevation?",
            "expected_source": "cloud_security_policy.md",
            "expected_substrings": ["role_sec_admin", "dual-party", "2-hour"],
            "question_type": "markdown_list",
        },
        {
            "id": "Q09",
            "question": "What are the SEV-1 initial acknowledgement and customer advisory SLA deadlines?",
            "expected_source": "cloud_security_policy.md",
            "expected_substrings": ["15 minutes", "24 hours"],
            "question_type": "markdown_factual",
        },
        {
            "id": "Q10",
            "question": "When do AtlasRAG API Bearer JWT tokens expire and when should clients refresh them?",
            "expected_source": "api_engineering_guide.md",
            "expected_substrings": ["3600 seconds", "48 minutes"],
            "question_type": "markdown_factual",
        },
        {
            "id": "Q11",
            "question": "What is the maximum payload size and document count for POST /v2/documents/ingest?",
            "expected_source": "api_engineering_guide.md",
            "expected_substrings": ["25 MB", "500 documents"],
            "question_type": "markdown_factual",
        },
        {
            "id": "Q12",
            "question": "What are the RPM and burst limits for the Standard Team Tier API quota?",
            "expected_source": "api_engineering_guide.md",
            "expected_substrings": ["600 requests per minute", "100 requests"],
            "question_type": "markdown_list",
        },
        {
            "id": "Q13",
            "question": "What exact jittered exponential backoff formula and default constants does the AtlasRAG SDK use?",
            "expected_source": "api_engineering_guide.md",
            "expected_substrings": ["cap_seconds", "base_seconds = 0.5", "32.0"],
            "question_type": "markdown_formula",
        },
        {
            "id": "Q14",
            "question": "During incident INC-2026-1142, how long did the EU-West degradation last and how high did p99 latency spike?",
            "expected_source": "ml_ops_incident_postmortem.txt",
            "expected_substrings": ["95 minutes", "4,850 ms"],
            "question_type": "narrative_factual",
        },
        {
            "id": "Q15",
            "question": "What happened at 14:39 UTC during incident INC-2026-1142 to isolate the ingestion queue?",
            "expected_source": "ml_ops_incident_postmortem.txt",
            "expected_substrings": ["14:39 UTC", "Priya Nair", "eu-west-ingest-03"],
            "question_type": "incident_timeline",
        },
        {
            "id": "Q16",
            "question": "Why did oversized 9,200-character runbook sections enter the embedding queue in INC-2026-1142?",
            "expected_source": "ml_ops_incident_postmortem.txt",
            "expected_substrings": ["MarkdownHeaderTextSplitter", "9,200-character"],
            "question_type": "cross_paragraph",
        },
        {
            "id": "Q17",
            "question": "Who owns the Mandatory Second-Pass Size Guard corrective action and when was it due?",
            "expected_source": "ml_ops_incident_postmortem.txt",
            "expected_substrings": ["Ingestion Team", "Nov 22, 2026"],
            "question_type": "narrative_factual",
        },
        {
            "id": "Q18",
            "question": "What default rrf_k constant is used by reciprocal_rank_fusion in sample_retriever_module.py?",
            "expected_source": "sample_retriever_module.py",
            "expected_substrings": ["RECIPROCAL_RANK_CONSTANT_K", "60"],
            "question_type": "python_code",
        },
        {
            "id": "Q19",
            "question": "What does cosine_similarity return when either input vector has near-zero L2 norm?",
            "expected_source": "sample_retriever_module.py",
            "expected_substrings": ["1e-12", "0.0"],
            "question_type": "python_code",
        },
        {
            "id": "Q20",
            "question": "How does ContextBudgetAssembler filter weak candidates and respect MAX_CONTEXT_TOKENS?",
            "expected_source": "sample_retriever_module.py",
            "expected_substrings": ["DEFAULT_SIMILARITY_CUTOFF", "3072"],
            "question_type": "python_code",
        },
        {
            "id": "Q21",
            "question": "How much does AtlasRAG Enterprise charge per 10,000 indexed chunks and for overage queries?",
            "expected_source": "faq_knowledge_base.json",
            "expected_substrings": ["$0.08", "$0.15"],
            "question_type": "json_faq",
        },
        {
            "id": "Q22",
            "question": "What is the WordPiece token limit of BAAI/bge-small-en-v1.5 according to the FAQ?",
            "expected_source": "faq_knowledge_base.json",
            "expected_substrings": ["512 WordPiece tokens", "truncated"],
            "question_type": "json_faq",
        },
        {
            "id": "Q23",
            "question": "What error code is returned when a PDF exceeds 100 MB or 2,500 pages?",
            "expected_source": "faq_knowledge_base.json",
            "expected_substrings": ["FILE_LIMIT_EXCEEDED", "2,500 pages"],
            "question_type": "json_faq",
        },
        {
            "id": "Q24",
            "question": "Why does Hierarchical chunking maintain both chunks.jsonl and parents.jsonl?",
            "expected_source": "faq_knowledge_base.json",
            "expected_substrings": ["chunks.jsonl", "parents.jsonl", "parent_id"],
            "question_type": "json_faq",
        },
    ]


def generate_corpus_and_eval(config: IngestionConfig | None = None) -> dict[str, Path]:
    """Generate the complete multi-format raw corpus and 24-item golden evaluation dataset."""
    cfg = config or IngestionConfig()
    raw_dir = cfg.resolved_raw_dir()
    eval_path = cfg.resolved_eval_dataset_path()
    raw_dir.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    pdf_path = raw_dir / "handbook_rag_architecture.pdf"
    _build_pdf_handbook(pdf_path)

    sec_md_path = raw_dir / "cloud_security_policy.md"
    sec_md_path.write_text(_cloud_security_markdown(), encoding="utf-8")

    api_md_path = raw_dir / "api_engineering_guide.md"
    api_md_path.write_text(_api_engineering_markdown(), encoding="utf-8")

    postmortem_path = raw_dir / "ml_ops_incident_postmortem.txt"
    postmortem_path.write_text(_mlops_postmortem_txt(), encoding="utf-8")

    py_path = raw_dir / "sample_retriever_module.py"
    py_path.write_text(_sample_retriever_py(), encoding="utf-8")

    faq_path = raw_dir / "faq_knowledge_base.json"
    faq_path.write_text(
        json.dumps(_faq_knowledge_base(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    eval_items = _build_eval_dataset()
    eval_path.write_text(
        json.dumps(eval_items, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "pdf": pdf_path,
        "security_md": sec_md_path,
        "api_md": api_md_path,
        "postmortem_txt": postmortem_path,
        "retriever_py": py_path,
        "faq_json": faq_path,
        "eval_dataset": eval_path,
    }
