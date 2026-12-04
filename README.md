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

# 4. Query across retrieval strategies (body flag or `x-retrieval-mode` gRPC header)
docker compose run --rm rag-tools ragctl query \
  "How does Reciprocal Rank Fusion combine BM25 and dense vector rankings?" \
  --mode hybrid_rrf --header-mode

# 5. Re-run a near-duplicate query to observe a Redis Stack semantic cache hit
docker compose run --rm rag-tools ragctl query \
  "How does Reciprocal Rank Fusion merge BM25 and dense embeddings?" \
  --mode hybrid_rrf

# 6. Inspect live cache hit rate, token savings, and per-stage p50/p95/p99 latencies
docker compose run --rm rag-tools ragctl metrics
```

---

## Empirical Benchmark Suite (`rag-eval`) & Load Testing (`ragctl bench`)

### Run the 4-Mode Empirical Audit
Evaluates `bm25`, `dense`, `hybrid_rrf`, and `hybrid_rerank` on any BEIR-format dataset (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`) and writes `eval/reports/benchmark_report.md`:

```bash
docker compose run --rm rag-tools rag-eval \
  --addr http://rag-gateway:50051 \
  --dataset eval/datasets/scifact_mini \
  --output eval/reports/benchmark_report.md
```

### Run High-Concurrency gRPC Load Test
```bash
docker compose run --rm rag-tools ragctl bench \
  --mode hybrid_rrf \
  --concurrency 16 \
  --requests 300 \
  --repeat-ratio 0.6
```

### Sample Measured Results — Official BEIR SciFact (5,183 Abstracts, 300 Test Queries)
Reproducible via `./eval/download_beir.sh scifact` and `rag-eval --dataset eval/datasets/scifact --output eval/reports/beir_scifact_report.md` against containerized PostgreSQL 16 (`pgvector` HNSW + `tsvector` GIN) and Redis Stack (`RediSearch` HNSW + Streams):

| Mode | Recall@5 | MRR@10 | Faithfulness | Citation Grounding | p50 (ms) | p95 (ms) | Est. Cost / 1k |
|------|---------:|-------:|-------------:|-------------------:|---------:|---------:|---------------:|
| `bm25` | 0.444 | 0.320 | 0.932 | 0.998 | 49.60 | 148.35 | $0.1767 |
| `dense` | 0.432 | 0.353 | 0.936 | 1.000 | 38.94 | 51.23 | $0.1590 |
| `hybrid_rrf` | 0.492 | 0.404 | 0.937 | 1.000 | 53.47 | 80.83 | $0.1703 |
| `hybrid_rerank` | **0.561** | **0.500** | **0.937** | 0.999 | 51.39 | 90.17 | $0.1672 |

**Key Empirical Takeaways:**
- **Dense-Only Regressed vs. BM25 on Biomedical Jargon:** `dense` Recall@5 (`0.432`) trailed `bm25` (`0.444`, `-0.012`) on exact-acronym/gene queries, despite being faster at p95 (`51.23 ms` vs `148.35 ms`).
- **Single-Query SQL Hybrid RRF Beat Both:** `hybrid_rrf` gained **+4.8 pts Recall@5** (`0.492`) and **+8.4 pts MRR@10** (`0.404`) over `bm25` in one PostgreSQL CTE round-trip (`80.83 ms` p95).
- **Reranking Justified Its Overhead:** `hybrid_rerank` added only `+9.34 ms` p95 latency over `hybrid_rrf` while lifting Recall@5 by **+6.9 pts** (`0.561`) and MRR@10 by **+9.6 pts** (`0.500`).
- **High-Concurrency gRPC Load Test (`ragctl bench --mode hybrid_rerank --concurrency 16 --requests 300`, 5,183-doc SciFact corpus):**
  - **Cold cache (0% hit rate):** `138.5 req/s`, `p50 = 108.73 ms`, `p95 = 183.29 ms`, `p99 = 218.24 ms` (`0` errors)
  - **Warm Redis Stack semantic cache (100% hit rate):** **`12,260.7 req/s`** (**88.5x throughput**), `p50 = 1.05 ms`, **`p95 = 2.14 ms`** (**85.6x faster**), `p99 = 2.81 ms` (`0` errors)

Full auto-generated BEIR SciFact report (including top-20 per-query divergence table): [`eval/reports/beir_scifact_report.md`](eval/reports/beir_scifact_report.md).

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
