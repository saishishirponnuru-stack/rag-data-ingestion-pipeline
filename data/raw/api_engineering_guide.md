# AtlasRAG API Engineering Guide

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
