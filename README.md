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

**Zero-Shot Cross-Domain Generalization — BEIR NFCorpus (3,633 Docs, 323 Queries, Unchanged Parameters)** ([`beir_nfcorpus_adaptive_report.md`](eval/reports/beir_nfcorpus_adaptive_report.md)):
*(Note: NFCorpus averages ~38 relevant documents per query, capping theoretical Recall@5 near ~0.15; MRR@10 measures top-rank precision.)*

| Mode | NFCorpus Recall@5 | NFCorpus MRR@10 | Rerank % | p50 (ms) | p95 (ms) | Avg Rerank (ms) |
|------|------------------:|----------------:|---------:|---------:|---------:|----------------:|
| `bm25` | 0.080 | 0.363 | 0.0% | **9.10** | **31.17** | 0.00 |
| `dense` (`bge-small-en-v1.5`) | 0.109 | 0.534 | 0.0% | 38.88 | 43.97 | 0.00 |
| `hybrid_rrf` (weighted `0.25/0.75`) | 0.117 | 0.525 | 0.0% | 31.04 | 44.32 | 0.00 |
| `hybrid_rerank` (always-on `jina-turbo`) | 0.124 | 0.561 | 100.0% | 275.71 | 402.18 | 240.52 |
| **`hybrid_adaptive` (confidence-gated)** | **0.125** | **0.563** | **88.9%** | 254.46 | **332.80** | **200.52** |

- **Zero-Shot Transfer Confirmed:** Without retuning a single weight or threshold, weighted SQL RRF (`0.25/0.75`) beat `dense` by **+7.3% relative Recall@5** (`0.117` vs `0.109`) at identical p95 latency (`44.32 ms` vs `43.97 ms`), and `hybrid_adaptive` automatically adapted to NFCorpus's broader multi-doc ambiguity (escalating to reranking on `88.9%` of queries vs `53.0%` on SciFact) to achieve **#1 Recall@5 (`0.125`) and #1 MRR@10 (`0.563`) on both BEIR domains** while shaving `-69.4 ms` off always-on rerank p95 latency.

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
