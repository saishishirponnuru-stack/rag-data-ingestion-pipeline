# Cloud Security & Data Governance Policy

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
