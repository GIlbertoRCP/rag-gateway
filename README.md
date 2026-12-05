# `rag-gateway`

**Production Hybrid-Search RAG gRPC Gateway & Empirical Audit Engine (Pure Rust — Zero Web Frameworks)**

A containerized, high-concurrency RAG serving gateway built on **Rust (`tokio` + `tonic` gRPC)**, **PostgreSQL (`pgvector` HNSW + `tsvector` full-text search)**, and **Redis Stack (RediSearch HNSW semantic cache + Redis Streams)**—paired with a decoupled async faithfulness auditor worker, a native HDR-histogram load generator (`ragctl`), and an automated BEIR-format empirical benchmark suite (`rag-eval`).

---

## Architecture

```text
ragctl CLI / Load Gen / rag-eval
        │  gRPC (Protobuf over HTTP/2)
        ▼
┌───────────────────────────────────────────────────────────┐
│  rag-gateway (Rust + tonic + tokio)                       │
│  1. Per-client token-bucket rate limiter                  │
│  2. Embedding (ONNX BGE-small / OpenAI-compat / Mock)     │
│  3. Redis Stack HNSW Semantic Cache (cosine >= 0.92)      │
│  4. Multi-strategy Postgres retrieval:                    │
│       bm25 | dense | hybrid_rrf (single SQL CTE)          │
│       hybrid_rerank (+ Cross-Encoder reranker)            │
│  5. Citation-grounded generation + span verification      │
│  6. HDR Histogram stage latency metrics & Postgres logs   │
└──────────────┬─────────────────────────┬──────────────────┘
               │ (sync query / async log)│ (sampled X% via XADD)
               ▼                         ▼
┌──────────────────────────┐   ┌────────────────────────────┐
│ PostgreSQL 16 + pgvector │   │ Redis Stack (HNSW + Stream)│
│ - documents & chunks     │   │ - idx:rag_cache (KNN)      │
│ - HNSW + GIN indexes     │   │ - rag:audit:stream         │
│ - query_logs             │   └─────────────┬──────────────┘
│ - audit_results          │                 │ XREADGROUP / XACK
└──────────────▲───────────┘                 ▼
               │               ┌────────────────────────────┐
               └───────────────│ rag-worker (Async Auditor) │
             write audit scores│ Faithfulness & grounding   │
                               └────────────────────────────┘
```

---

## Workspace Crates

| Crate | Purpose |
|-------|---------|
| `crates/rag-proto` | Protobuf contract (`proto/rag_gateway.proto`) & generated `tonic` client/server stubs |
| `crates/rag-core` | Config, chunker, strict `[chunk_id]` citation span verifier, token-bucket limiter, HDR Histogram telemetry |
| `crates/rag-ml` | Pluggable `Embedder`, `Reranker`, and `LlmGenerator` traits (local ONNX Runtime via `--features onnx`, OpenRouter/vLLM HTTP client, and deterministic offline/CI mock backend) |
| `crates/rag-store` | `sqlx` async PostgreSQL pool, single-query SQL Reciprocal Rank Fusion (RRF), telemetry & audit storage |
| `crates/rag-cache` | Redis Stack RediSearch HNSW semantic cache (`FT.CREATE` / `FT.SEARCH`) and Redis Streams consumer-group queue |
| `crates/rag-gateway` | Main gRPC server (`Query`, `Ingest`, `GetMetrics`, `HealthCheck`) |
| `crates/rag-worker` | Standalone container consuming `rag:audit:stream` via `XREADGROUP`, scoring answer faithfulness, writing to Postgres |
| `crates/rag-cli` | `ragctl` CLI client (`health`, `ingest`, `query`, `metrics`, and high-concurrency `bench` load tester) |
| `crates/rag-eval` | Empirical BEIR-format benchmark runner generating Markdown comparison & overhead verdict reports |

---

## Quickstart (Docker Compose)

No local Rust toolchain is required—everything compiles and runs in containers.

```bash
# 1. Start PostgreSQL (pgvector), Redis Stack, rag-gateway, and rag-worker
docker compose up -d --build

# 2. Check health of gateway, Postgres, and Redis
docker compose run --rm rag-tools ragctl health

# 3. Ingest the included BEIR-format corpus
docker compose run --rm rag-tools ragctl ingest --file eval/datasets/scifact_mini/corpus.jsonl

# 4. Query across retrieval strategies (body flag, `x-retrieval-mode` header, or `--stream` for HTTP/2 server streaming + TTFT)
docker compose run --rm --no-deps rag-tools ragctl query \
  "Does vitamin D deficiency increase the risk of developing multiple sclerosis?" \
  --mode hybrid_adaptive --stream

# 5. Re-run a paraphrased query to observe a Redis Stack semantic cache hit (<15ms TTFT)
docker compose run --rm --no-deps rag-tools ragctl query \
  "Is low vitamin D associated with a higher likelihood of multiple sclerosis?" \
  --mode hybrid_adaptive --stream

# 6. Inspect live cache hit rate, adaptive rerank gate rate, token savings, and per-stage + TTFT p50/p95/p99 latencies
docker compose run --rm --no-deps rag-tools ragctl metrics
```

---

## Empirical Benchmark Suite (`rag-eval`) & Load Testing (`ragctl bench`)

### Run the 5-Mode Empirical Audit & Semantic Cache Threshold Sweep
Evaluates `bm25`, `dense`, `hybrid_rrf`, `hybrid_rerank`, and `hybrid_adaptive` on any BEIR-format dataset (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`):

```bash
docker compose run --rm --no-deps rag-tools rag-eval \
  --addr http://rag-gateway:50051 \
  --dataset eval/datasets/scifact \
  --output eval/reports/beir_scifact_adaptive_report.md

# Sweep semantic cache thresholds (0.82–0.98) on paraphrase vs. hard-negative pairs:
docker compose run --rm --no-deps rag-tools rag-eval \
  --addr http://rag-gateway:50051 \
  --cache-sweep eval/datasets/cache_pairs.jsonl \
  --sweep-label polarity-guarded \
  --output eval/reports/semantic_cache_sweep_guarded.md
```

### Run High-Concurrency gRPC Load Test
```bash
docker compose run --rm rag-tools ragctl bench \
  --mode hybrid_rrf \
  --concurrency 16 \
  --requests 300 \
  --repeat-ratio 0.6
```

### Measured Empirical Results — Official BEIR SciFact (5,183 Abstracts, 300 Test Queries)

Reproducible via `./eval/download_beir.sh scifact` and `rag-eval` against containerized PostgreSQL 16 (`pgvector` HNSW + `tsvector` GIN) and Redis Stack (`RediSearch` HNSW + Streams).

#### A. Native In-Process Rust ONNX Runtime (`BAAI/bge-small-en-v1.5` + `jina-reranker-v1-turbo-en`)
Compiled with `ENABLE_ONNX=true` (`--features rag-gateway/onnx`), running transformer bi-encoder and cross-encoder inference directly inside the Rust gRPC server with zero Python runtime.

**Iteration 1 — Baseline Audit (Unweighted RRF `0.5/0.5`, Always-On Reranking)** ([`beir_scifact_onnx_report.md`](eval/reports/beir_scifact_onnx_report.md)):
- Revealed two real regressions: equal-weight SQL RRF (`0.718` R@5, `0.600` MRR@10) *lost* to `dense` (`0.744` R@5, `0.672` MRR@10) because noisy BM25 hits (`0.444`) diluted neural rankings; and always-on cross-encoder reranking inflated p95 latency **9.0x** (`850.94 ms` vs `94.59 ms`) for only `+0.8 pts` R@5 over `dense`.

**Iteration 2 — Weighted SQL RRF (`0.25/0.75`) + Confidence-Gated `hybrid_adaptive` Router** ([`beir_scifact_adaptive_report.md`](eval/reports/beir_scifact_adaptive_report.md)):

| Mode | Recall@5 | MRR@10 | Faithfulness | Grounding | Rerank % | p50 (ms) | p95 (ms) | Avg Rerank (ms) | Est. Cost / 1k |
|------|---------:|-------:|-------------:|----------:|---------:|---------:|---------:|----------------:|---------------:|
| `bm25` | 0.444 | 0.320 | 0.932 | 0.998 | 0.0% | 54.94 | 139.13 | 0.00 | $0.1767 |
| `dense` (`bge-small-en-v1.5`) | 0.744 | 0.672 | 0.932 | 0.996 | 0.0% | **47.90** | **53.70** | 0.00 | **$0.1608** |
| `hybrid_rrf` (**weighted 0.25/0.75**) | 0.762 | 0.651 | **0.934** | **0.998** | 0.0% | 60.70 | 88.83 | 0.00 | $0.1646 |
| `hybrid_rerank` (`+ jina-turbo`) | 0.756 | 0.682 | 0.932 | 0.996 | 100.0% | 297.73 | 413.44 | 236.59 | $0.1611 |
| **`hybrid_adaptive` (confidence-gated)** | **0.766** | **0.699** | 0.933 | 0.996 | **53.0%** | 237.95 | 372.74 | **122.39** | $0.1638 |

**Key Empirical Breakthroughs:**
- **Weighted Single-Query SQL RRF (`0.25 / 0.75`) Fixed the Hybrid Regression:** Recall@5 jumped **+4.4 pts** (`0.718` -> **`0.762`**) and MRR@10 jumped **+5.1 pts** (`0.600` -> `0.651`) with zero extra database round-trips—outperforming both `dense` (`+1.8 pts`) and always-on `hybrid_rerank` (`+0.6 pts`) at **`88.83 ms` p95** (**4.65x faster** than always-on reranking).
- **Confidence-Gated `hybrid_adaptive` Achieved #1 Accuracy While Cutting Rerank Compute Nearly in Half:** Gating the ONNX cross-encoder on top-1 dense confidence (`>= 0.76`) and top-1/top-2 document margin (`>= 0.025`) skipped reranking on **47.0%** of queries (`141/300`), cutting avg rerank compute by **114.2 ms/query** (`122.39 ms` vs `236.59 ms`) while beating *every* strategy—including 100% always-on reranking—on both **Recall@5 (`0.766`)** and **MRR@10 (`0.699`)** by preventing cross-encoder over-correction on high-confidence hits.
- **Neural Semantic Caching (`BAAI/bge-small-en-v1.5` + Redis Stack HNSW):**
  - Cold pass p95 `112.00 ms` -> Warm cache p95 **`10.34 ms`** (**10.83x faster**, `100%` hit rate).
  - Live paraphrase verification: `"Does vitamin D deficiency increase the risk of developing multiple sclerosis?"` (`51.63 ms`, miss) -> `"Is low vitamin D associated with a higher likelihood of multiple sclerosis?"` (**`4.46 ms`, cosine sim `0.9365`**, `$0.00` token cost).

**Zero-Shot Cross-Domain Generalization — BEIR NFCorpus (3,633 Docs, 323 Queries, Graded `nDCG@10`, Unchanged Parameters)** ([`beir_nfcorpus_ndcg10_report.md`](eval/reports/beir_nfcorpus_ndcg10_report.md)):

| Mode | **nDCG@10** | **P@5** | Recall@5 | MRR@10 | Rerank % | p50 (ms) | p95 (ms) |
|------|------------:|--------:|---------:|-------:|---------:|---------:|---------:|
| `bm25` | 0.213 | 0.213 | 0.086 | 0.373 | 0.0% | **8.62** | **30.05** |
| `dense` (`bge-small-en-v1.5`) | 0.313 | 0.324 | 0.126 | 0.545 | 0.0% | 38.81 | 43.49 |
| `hybrid_rrf` (weighted `0.25/0.75`) | 0.314 | 0.323 | 0.128 | 0.533 | 0.0% | 29.10 | 44.38 |
| `hybrid_rerank` (always-on `jina-turbo`) | 0.331 | 0.332 | 0.135 | 0.566 | 100.0% | 348.67 | 466.18 |
| **`hybrid_adaptive` (confidence-gated)** | **0.334** | **0.334** | **0.137** | **0.568** | **89.8%** | 341.50 | 452.86 |

- **Zero-Shot Transfer Confirmed:** Without retuning a single weight or threshold, `hybrid_adaptive` won **#1 across every retrieval metric on both BEIR domains** (`SciFact`: `0.766` R@5 / `0.699` MRR@10; `NFCorpus`: `0.334` nDCG@10 / `0.334` P@5 / `0.568` MRR@10), automatically adapting its rerank rate from `53.0%` (sharp single-claim SciFact) to `89.8%` (broad multi-doc NFCorpus).

**3rd BEIR Domain — BEIR ArguAna Counter-Argument Retrieval (8,674 Docs, 200 Paragraph Queries)** ([baseline](eval/reports/beir_arguana_adaptive_report.md) -> [query-length-aware dynamic RRF](eval/reports/beir_arguana_dynamic_rrf_report.md)):

| Mode | **nDCG@10** | **Recall@5** | MRR@10 | Rerank % | p50 (ms) | p95 (ms) |
|------|------------:|-------------:|-------:|---------:|---------:|---------:|
| `bm25` (16-term FTS cap) | 0.031 | 0.060 | 0.021 | 0.0% | **257.02** | **463.87** |
| `dense` (`bge-small-en-v1.5`) | 0.332 | 0.600 | 0.242 | 0.0% | 836.10 | 1136.64 |
| `hybrid_rrf` (static `0.25/0.75`) | 0.248 | 0.460 | 0.177 | 0.0% | 409.34 | 487.68 |
| `hybrid_rrf` (**dynamic query-length RRF**) | 0.332 | 0.600 | 0.242 | 0.0% | 774.14 | 1016.32 |
| `hybrid_rerank` (always-on `jina-turbo`) | 0.314 | 0.575 | 0.226 | 100.0% | 2054.14 | 2709.50 |
| **`hybrid_adaptive` (dynamic RRF + confidence gate)** | **0.336** | **0.610** | **0.243** | **5.5%** | 728.58 | 1705.98 |

- **Query-Length-Aware Dynamic RRF (`compute_dynamic_rrf_weights`):** On 150-word counter-argument paragraphs, lexical `bm25` collapses (`0.031` nDCG@10), causing static `0.25/0.75` RRF to drop to `0.248`. Smoothly decaying `bm25_weight` to `0.0` on long queries (`30..60` words) lifted `hybrid_rrf` **`0.248 -> 0.332`** (+33.9% relative) and lifted **`hybrid_adaptive` to #1 across all 3 BEIR domains** (`SciFact`, `NFCorpus`, and `ArguAna`: `0.336` nDCG@10, `0.610` R@5, skipping **94.5%** of reranks at `2.82x` lower p50 than always-on reranking).
- **Long-Query SQL Optimization (`MAX_FTS_QUERY_TERMS=16`):** Benchmarking ArguAna exposed `2.1s–3.6s` PostgreSQL `ts_rank_cd` slow queries on 100+-term OR queries; capping `build_or_tsquery` to the top 16 longest (highest-specificity) tokens cut `bm25` latency **~18x** without affecting short queries.

**ONNX Runtime Session Pooling vs. CPU Thread Oversubscription Study (`hybrid_rerank`, `concurrency=8`, 16 CPU cores):**
- Adding an async semaphore-backed `SessionPool<T>` (`crates/rag-ml/src/pool.rs`) and benchmarking `pool=1` vs `pool=2` vs `pool=4` empirically revealed classic ONNX Runtime intra-op thread oversubscription: because `fastembed` spawns full-width `num_cpus` (`16`) threads per session, `pool=2` (`2.3 req/s`, `3.99s` p95) and `pool=4` (`2.2 req/s`, `4.55s` p95) suffered **-26% to -29% retrograde scaling** vs. `pool=1` (`3.1 req/s`, `2.84s` p95). Accordingly, single-node CPU defaults stay at `pool=1` while `ONNX_*_POOL_SIZE` remains configurable for multi-GPU/bounded-thread deployments.

#### B. Semantic Cache Threshold Sweep (`0.82`–`0.98`) & Lexical Polarity/Numeric Guard
Evaluated on 50 biomedical pairs ([`eval/datasets/cache_pairs.jsonl`](eval/datasets/cache_pairs.jsonl): 20 paraphrases, 20 hard-negative antonyms/negations/gene-swaps, 10 unrelated) using live `BAAI/bge-small-en-v1.5` ONNX + Redis Stack HNSW:

| Threshold (`tau`) | Vector-Only TP Hit | Vector-Only Hard-Neg FP | Vector-Only Precision | Guarded TP Hit | Guarded Hard-Neg FP | Guarded Precision | Guarded F1 |
|------------------:|-------------------:|------------------------:|----------------------:|---------------:|--------------------:|------------------:|-----------:|
| `0.82` | 95.0% | **100.0%** (20/20) | 0.487 | **85.0%** | **5.0%** (1/20) | **0.944** | **0.895** |
| `0.85` | 90.0% | **100.0%** (20/20) | 0.474 | **80.0%** | **5.0%** (1/20) | **0.941** | **0.865** |
| `0.90` | 70.0% | 95.0% (19/20) | 0.424 | 60.0% | 5.0% (1/20) | 0.923 | 0.727 |
| `0.92` | 70.0% | 85.0% (17/20) | 0.452 | 60.0% | 5.0% (1/20) | 0.923 | 0.727 |
| `0.94` | 55.0% | 70.0% (14/20) | 0.440 | 45.0% | **0.0%** (0/20) | **1.000** | 0.621 |
| `0.98` | 5.0% | 30.0% (6/20) | 0.143 | 5.0% | **0.0%** (0/20) | **1.000** | 0.095 |

- **Why Naive Vector-Only Semantic Caching Fails on Clinical/Technical Queries:** Bi-encoders assign near-identical embeddings to opposite-meaning queries (`"ALDH1 ... better"` vs `"ALDH1 ... poorer"` = `0.9887`, `"BRCA1 ..."` vs `"BRCA2 ..."` = `0.9857`, `"CRP is predictive"` vs `"CRP is not predictive"` = `0.9512`). Even at `tau = 0.98`, 30% of hard negatives still collided.
- **`<20µs` Lexical Polarity/Numeric Guard (`crates/rag-core/src/cache_guard.rs`):** Verifying negation parity, clinical antonym polarity, and numeric/gene identifiers before serving a Redis cache hit slashed hard-negative collisions from **100% -> 5%** at `tau = 0.85` (`0.941` precision, `0.865` F1) and **0%** at `tau >= 0.94` (`1.000` precision).
- Full sweep reports: [`semantic_cache_sweep_vector_only.md`](eval/reports/semantic_cache_sweep_vector_only.md) vs [`semantic_cache_sweep_guarded.md`](eval/reports/semantic_cache_sweep_guarded.md).

#### C. Pure-Infrastructure / High-Concurrency Load Profile (Offline Mock ML Mode)
Isolates Rust gRPC + PostgreSQL `pgvector`/FTS + Redis Stack + `rag-worker` overhead on the same 5,183-document SciFact index ([`eval/reports/beir_scifact_report.md`](eval/reports/beir_scifact_report.md)):
- **`ragctl bench --mode hybrid_rerank --concurrency 16 --requests 300`:**
  - **Cold cache (`0%` hit):** `138.5 req/s`, `p50 = 108.73 ms`, `p95 = 183.29 ms`, `p99 = 218.24 ms` (`0` errors)
  - **Warm Redis Stack semantic cache (`100%` hit):** **`12,260.7 req/s`** (**88.5x throughput**), `p50 = 1.05 ms`, **`p95 = 2.14 ms`** (**85.6x faster**), `p99 = 2.81 ms` (`0` errors)
- **Async Faithfulness Auditor (`rag-worker`):** `815 / 815` sampled live requests consumed via Redis Streams `XREADGROUP`, audited (`avg_faithfulness = 0.932`, `avg_citation_coverage = 0.998`), and persisted to Postgres `audit_results` off the critical path.

#### D. Production Resilience & Live Chaos Test (Redis Outage + Self-Healing Recovery)
To guarantee zero-downtime degradation when the semantic cache layer fails, `rag-gateway` wraps all Redis cache operations in a lock-free `CircuitBreaker` (`Closed` / `Open` / `HalfOpen`, `crates/rag-core/src/circuit_breaker.rs`) with per-op `tokio::time::timeout` (`CACHE_OP_TIMEOUT_MS=250`), while `rag-worker` runs periodic `XAUTOCLAIM` crash recovery for stale PEL entries and routes poison-pill messages exceeding `AUDIT_MAX_RETRIES` to a Redis Dead-Letter Queue (`rag:audit:dlq`).

**Live 3-Phase Redis Outage Chaos Test (`ENABLE_ONNX=true`, `CACHE_CB_FAILURE_THRESHOLD=3`, `CACHE_CB_COOLDOWN_SECS=5`):**
1. **Dependency Failure Detection (`docker compose stop redis`):** `ragctl health` immediately reports `healthy=false`, `postgres_ok=true`, `redis_ok=false`.
2. **Zero-Error Fail-Open Under Load (`ragctl bench --mode dense --concurrency 4 --requests 20`):**
   - **20 / 20 succeeded (`0` errors)** at `32.0 req/s` (`p50 = 80.77 ms`).
   - Initial requests hit the `250 ms` timeout ceiling (`cache p95 = 251.65 ms`) and trip the breaker `open`; the remaining **16 / 20 requests bypass Redis in `0.00 ms`** (`cache p50 = 0.00 ms`, `Cache Circuit Breaker : open (16 fail-open bypasses)`), serving grounded answers directly from PostgreSQL `pgvector`.
3. **Automatic Self-Healing Recovery (`docker compose start redis`):**
   - After the 5s cooldown, the `HalfOpen` probe automatically detects the wiped ephemeral RediSearch HNSW index (`no such index`), recreates `idx:rag_cache` (and `rag-auditors` on `NOGROUP`), and closes the breaker (`Cache Circuit Breaker : closed`).
   - The very next query returns a live Redis semantic cache **HIT (`sim=1.0000`)** in **`5.37 ms` total** (`cache = 0.71 ms`, `0` tokens, `$0.000000`).

#### E. End-to-End Multi-Tenant Isolation (`tenant_id`)
Every ingestion, retrieval, cache lookup, rate-limit bucket, and async audit is strictly scoped to a validated `tenant_id` (passed via proto field or `x-tenant-id` gRPC metadata header, defaulting to `default`):
- **PostgreSQL (`migrations/0002_multi_tenancy.sql`, `crates/rag-store`):** Composite keys `(tenant_id, doc_id)` / `(tenant_id, id)` allow distinct tenants to ingest identical `doc_id`s safely, every BM25/dense/RRF query filters `WHERE tenant_id = $1`, and pool connections enable `pgvector 0.8+` `SET hnsw.iterative_scan = relaxed_order` so small tenants maintain full HNSW recall alongside large tenants.
- **Redis Stack HNSW (`idx:rag_cache_v2`, `crates/rag-cache`):** Semantic cache lookups enforce `(@tenant_id:{<escaped>} @mode:{<mode>})=>[KNN 1 ...]` with strict `[a-z0-9_-]` input validation at the gRPC boundary to block RediSearch TAG injection.
- **Live Verification (`acme-corp` vs. `globex-inc` alongside 3,633 `default` NFCorpus docs):** Both tenants ingested `doc_id="policy-1"` with distinct confidential payloads. Identical queries returned `Cache: MISS` across tenants (zero cross-tenant vector/BM25/cache leakage), then tenant-scoped **Cache HITs (`sim=1.0000`)** in **`4.12 ms`** (`globex-inc`) and **`8.74 ms`** (`acme-corp`), while injection payloads (`acme} | @mode:{bm25`) were rejected with `InvalidArgument`.
- **Document Deletion, GDPR Tenant Purge & Targeted Cache Invalidation (`DeleteDocument`, `PurgeTenant`):** Upserting (`Ingest`), deleting (`ragctl delete-doc`), or erasing a tenant (`ragctl purge-tenant --yes`) automatically runs `FT.SEARCH ... @tenant_id:{...} NOCONTENT` + `DEL` in Redis Stack so deleted private data is never served from stale cache entries while leaving other tenants' warm caches untouched (live-verified: deleting `acme-corp/policy-1` invalidated `2` `acme-corp` cache entries and returned `Cache: MISS` immediately, while `globex-inc` retained its warm `0.46 ms` cache HIT and `default`'s `3,633` docs remained untouched).
- **Constant-Time API Key Auth & Tenant Binding (`API_KEYS`, `crates/rag-core/src/auth.rs`):** Optional comma-separated `<secret>:<tenant_id|*>` policy enforced across all data/control RPCs (`x-api-key` or `Authorization: Bearer <key>`, keeping `HealthCheck` open for readiness probes) using constant-time byte comparison (`ct_eq`) and non-secret log identities. Live-verified: missing/wrong keys return `Unauthenticated`, cross-tenant spoofing (`acme-corp` key requesting `default`) returns `PermissionDenied`, tenant keys auto-bind when `--tenant` is omitted, and wildcard `*` admin keys operate across tenants via `ragctl --api-key`.
- **Native Rustls TLS / Mutual-TLS (`TLS_CERT_PATH`, `TLS_KEY_PATH`, `TLS_CLIENT_CA_PATH`):** Optional transport encryption and X.509v3 client-certificate verification built directly into `tonic` (`rag-gateway`) and `ragctl` (`--tls-ca-cert`, `--tls-domain`, `--tls-client-cert`, `--tls-client-key`). Live-verified against an mTLS gateway: plaintext HTTP/2 and missing-client-cert handshakes are rejected, while full X.509v3 mTLS connects cleanly.
- **Structured JSONB Metadata Filtering (`metadata_filter`, `migrations/0003_metadata_gin.sql`):** GIN `jsonb_path_ops` index on `documents.metadata` enables `@>` containment filtering across BM25, dense, and single-query hybrid RRF SQL (`ragctl query --filter department=engineering --filter year=2025`), with automatic semantic-cache bypass when filters are active to prevent cross-filter cache leakage.
- **Live Async Audit Inspection (`GetAuditSummary`, `ragctl audits`):** Tenant-scoped gRPC aggregation over `rag-worker`'s PostgreSQL `audit_results` table reporting per-mode sample counts, average faithfulness, citation coverage, and unsupported-claim totals (`4,172` live audited samples on `default`: `0.916` avg faithfulness, `0.997` avg citation coverage across all 5 retrieval modes).
- **Zero-Framework Prometheus `/metrics` Exporter (`METRICS_BIND_ADDR=0.0.0.0:9090`):** Pure `tokio::net::TcpListener` HTTP/1.1 listener serving `GET /metrics` (`text/plain; version=0.0.4`) and `GET /healthz` with live request, semantic cache hit/savings, adaptive-rerank, circuit-breaker state, and per-stage HDR latency percentiles (`embed`, `cache`, `retrieve`, `rerank`, `generate`, `ttft`, `total`).
- **Automated 9-Check CI End-to-End Test Suite ([`scripts/e2e_test.sh`](scripts/e2e_test.sh), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Runs on every push/PR against live PostgreSQL (`pgvector:pg16`) and Redis Stack containers verifying health probes, auth rejection, anti-spoofing, multi-tenant SQL + HNSW cache isolation, JSONB metadata filtering, HTTP/2 `QueryStream` TTFT, `DeleteDocument` targeted cache invalidation, `rag-worker` async audits, Prometheus `/metrics`, and GDPR `PurgeTenant` cleanup.
- **Distributed Trace Correlation & Cloud-Native Deployment (`crates/rag-core/src/trace.rs`, [`k8s/`](k8s/kustomization.yaml), [`ops/prometheus/`](ops/prometheus/alerts.yml)):** Propagates W3C `traceparent` + `x-request-id` + `x-cache-status` across gRPC response headers, structured JSON logs, Redis Streams `AuditEvent`, and `rag-worker`. Includes Kustomize manifests (`StatefulSet`, `Deployment`, `HPA`, `PodDisruptionBudget`, Downward-API consumer naming) and Prometheus SLO alerting rules (`RagGatewayRedisCircuitOpen`, `RagGatewayHighP95Latency`, `RagGatewayHighRateLimitRejections`, `RagGatewayLowCacheHitRate`).

---

## Switching to Live ONNX Models & OpenRouter / vLLM

1. Copy `.env.example` to `.env`.
2. To run **real local ONNX embeddings (`BAAI/bge-small-en-v1.5`) & cross-encoder reranking (`BAAI/bge-reranker-base`)** inside the Rust binary:
   ```bash
   ENABLE_ONNX=true RAG_EMBEDDER_BACKEND=onnx RAG_RERANKER_BACKEND=onnx docker compose up -d --build
   ```
3. To route grounded generation and LLM-as-judge faithfulness audits through **OpenRouter** or **vLLM**:
   ```bash
   RAG_LLM_BACKEND=openai \
   LLM_BASE_URL=https://openrouter.ai/api/v1 \
   LLM_API_KEY=sk-or-... \
   LLM_MODEL=openai/gpt-4o-mini \
   docker compose up -d
   ```
