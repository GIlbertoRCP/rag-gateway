# `rag-gateway` Empirical Retrieval & Audit Report

- **Generated:** 2026-12-04 03:09:31 UTC
- **Dataset:** `eval/datasets/scifact_mini` (30 documents, 15 queries, `top_k=5`)
- **Evaluation Protocol:** Cold cache (`bypass_cache=true`) per mode for fair retrieval comparison, followed by a dedicated semantic cache replay benchmark.

## 1. Retrieval Strategy Comparison

| Mode | Queries | Recall@5 | MRR@10 | Faithfulness | Citation Grounding | p50 (ms) | p95 (ms) | Avg Retrieve (ms) | Avg Rerank (ms) | Est. Cost / 1k Queries |
|------|--------:|---------:|-------:|-------------:|-------------------:|---------:|---------:|------------------:|----------------:|-----------------------:|
| `bm25` | 15 | 1.000 | 1.000 | 0.913 | 1.000 | 0.88 | 3.51 | 0.79 | 0.00 | $0.0949 |
| `dense` | 15 | 1.000 | 1.000 | 0.914 | 1.000 | 0.68 | 2.19 | 0.58 | 0.00 | $0.0966 |
| `hybrid_rrf` | 15 | 1.000 | 1.000 | 0.912 | 1.000 | 1.10 | 3.84 | 1.10 | 0.00 | $0.0978 |
| `hybrid_rerank` | 15 | 1.000 | 1.000 | 0.907 | 1.000 | 1.16 | 1.74 | 0.74 | 0.16 | $0.0978 |

## 2. Redis Stack Semantic Cache Impact

| Metric | Cold Pass | Warm Semantic Cache Pass | Delta / Speedup |
|--------|----------:|-------------------------:|----------------:|
| p95 End-to-End Latency | 2.11 ms | 0.45 ms | **4.65x faster** |
| Cache Hit Rate | 0.0% | 100.0% | Zero Postgres/LLM hits on warm traffic |

## 3. Empirical Audit Verdict (Complexity vs. Baseline Overhead)

- **Dense-Only Finding:** `dense` Recall@5 (1.000) did not meaningfully outperform `bm25` (1.000, delta=+0.000) at p95 latency 2.19 ms vs 3.51 ms. On exact-term/acronym queries, simple BM25 often matches dense-only retrieval without vector index complexity.
- **Single-Query Hybrid RRF:** `hybrid_rrf` achieved Recall@5=1.000 (delta +0.000 vs `bm25`) and MRR@10=1.000 in a single PostgreSQL CTE round-trip (avg retrieve 1.10 ms).
- **Reranker Overhead Finding:** `hybrid_rerank` incurred an avg rerank stage cost of 0.16 ms (p95 delta -2.10 ms vs `hybrid_rrf`) with minimal quality gain over `hybrid_rrf` (Recall@5 delta=+0.000, MRR@10 delta=+0.000). **Recommendation:** Default production traffic to `hybrid_rrf` + Redis semantic cache; reserve `hybrid_rerank` for high-stakes or ambiguous queries.

### Per-Query Divergence Highlights

| Query ID | Query | `bm25` R@5 | `dense` R@5 | `hybrid_rrf` R@5 | `hybrid_rerank` R@5 |
|----------|-------|-----------:|------------:|-----------------:|--------------------:|
| `q-01` | How does Reciprocal Rank Fusion combine BM25 and dense vector ra | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-02` | Which pgvector HNSW build parameters control the recall and memo | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-03` | How does Redis Stack semantic caching cut repeated query latency | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-04` | How do Redis Streams XREADGROUP consumer groups decouple async f | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-05` | When do cross-encoder rerankers fail to justify their tail laten | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-06` | How does strict citation verification prevent silent hallucinati | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-07` | How does token-bucket rate limiting return RESOURCE_EXHAUSTED to | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-08` | How does vLLM PagedAttention eliminate contiguous KV-cache memor | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-09` | How does FlashAttention-2 use GPU SRAM tiling to avoid materiali | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-10` | Why run ONNX Runtime BGE-small embeddings in-process inside a Ru | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-11` | How does ts_rank_cd with a GIN tsvector index handle rare acrony | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-12` | Why do HDR histograms catch tail latency regressions that mean l | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-13` | What role does AMPK activation play in metformin lowering hepati | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-14` | Why are BRCA1 mutated tumors sensitive to PARP inhibitors like o | 1.00 | 1.00 | 1.00 | 1.00 |
| `q-15` | How does FcRn pH-dependent endosomal recycling extend IgG monocl | 1.00 | 1.00 | 1.00 | 1.00 |
