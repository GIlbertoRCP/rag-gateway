# `rag-gateway` Empirical Retrieval & Audit Report

- **Generated:** 2026-12-04 21:58:32 UTC
- **Backends:** ML=`onnx-bge-small-en-v1.5+onnx-jina-reranker-v1-turbo-en` | LLM=`mock-grounded-llm`
- **Dataset:** `eval/datasets/nfcorpus` (3633 documents, 323 queries, `top_k=5`)
- **Evaluation Protocol:** Cold cache (`bypass_cache=true`) per mode for fair retrieval comparison, followed by a dedicated semantic cache replay benchmark.

## 1. Retrieval Strategy Comparison

| Mode | Queries | Recall@5 | MRR@10 | Faithfulness | Grounding | Rerank % | p50 (ms) | p95 (ms) | Avg Rerank (ms) | Est. Cost / 1k |
|------|--------:|---------:|-------:|-------------:|----------:|---------:|---------:|---------:|----------------:|---------------:|
| `bm25` | 323 | 0.080 | 0.363 | 0.843 | 0.945 | 0.0% | 9.10 | 31.17 | 0.00 | $0.1566 |
| `dense` | 323 | 0.109 | 0.534 | 0.894 | 0.998 | 0.0% | 38.88 | 43.97 | 0.00 | $0.1576 |
| `hybrid_rrf` | 323 | 0.117 | 0.525 | 0.895 | 0.999 | 0.0% | 31.04 | 44.32 | 0.00 | $0.1603 |
| `hybrid_rerank` | 323 | 0.124 | 0.561 | 0.887 | 0.997 | 100.0% | 275.71 | 402.18 | 240.52 | $0.1514 |
| `hybrid_adaptive` | 323 | 0.125 | 0.563 | 0.887 | 0.997 | 88.9% | 254.46 | 332.80 | 200.52 | $0.1521 |

## 2. Redis Stack Semantic Cache Impact

| Metric | Cold Pass | Warm Semantic Cache Pass | Delta / Speedup |
|--------|----------:|-------------------------:|----------------:|
| p95 End-to-End Latency | 62.66 ms | 9.14 ms | **6.85x faster** |
| Cache Hit Rate | 0.0% | 100.0% | Zero Postgres/LLM hits on warm traffic |

## 3. Empirical Audit Verdict (Complexity vs. Baseline Overhead)

- **Dense vs. BM25:** `dense` improved Recall@5 by +0.028 over `bm25` (0.109 vs 0.080), demonstrating value on paraphrased/conceptual queries.
- **Weighted Single-Query Hybrid RRF:** `hybrid_rrf` achieved Recall@5=0.117 (delta +0.036 vs `bm25`, +0.008 vs `dense`) and MRR@10=0.525 in a single PostgreSQL CTE round-trip (avg retrieve 27.71 ms).
- **Reranker Justification:** `hybrid_rerank` improved MRR@10 by +0.035 and Recall@5 by +0.007 over `hybrid_rrf` at a cost of +357.86 ms p95 latency (avg rerank stage 240.52 ms).
- **Confidence-Gated Adaptive Router (`hybrid_adaptive`):** Skipped cross-encoder reranking on **11.1%** of queries (rerank rate=88.9%), cutting avg rerank compute by **40.0 ms/query** (200.52 ms vs 240.52 ms) and reducing p50 latency from 275.71 ms -> **254.46 ms** while achieving Recall@5=0.125 (delta +0.001 vs always-on `hybrid_rerank`) and MRR@10=0.563.

### Per-Query Divergence Highlights (Top 20 Most Divergent Queries)

| Query ID | Query | `bm25` R@5 | `dense` R@5 | `hybrid_rrf` R@5 | `hybrid_rerank` R@5 |
|----------|-------|-----------:|------------:|-----------------:|--------------------:|
| `PLAIN-1039` | domoic acid | 0.00 | 1.00 | 1.00 | 1.00 |
| `PLAIN-1473` | kohlrabi | 1.00 | 0.00 | 1.00 | 1.00 |
| `PLAIN-1679` | myelopathy | 0.00 | 1.00 | 1.00 | 0.00 |
| `PLAIN-2281` | turnips | 0.00 | 0.00 | 0.00 | 1.00 |
| `PLAIN-3026` | Vitamin C-Enriched Bacon | 0.00 | 1.00 | 1.00 | 1.00 |
| `PLAIN-3074` | How to Help Prevent Abdominal Aortic Aneurysms | 0.00 | 1.00 | 1.00 | 1.00 |
| `PLAIN-307` | Vitamin D: Shedding some light on the new recommendations | 0.00 | 0.67 | 0.33 | 0.67 |
| `PLAIN-418` | Fresh fruit versus frozen--which is better? | 0.00 | 0.33 | 0.33 | 0.67 |
| `PLAIN-3053` | Dragon's Blood | 0.00 | 0.67 | 0.67 | 0.67 |
| `PLAIN-332` | Can antioxidant-rich spices counteract the effects of a high-fat mea | 0.00 | 0.50 | 0.50 | 0.50 |
| `PLAIN-371` | Any update on the scary in vitro avocado data? | 0.00 | 0.50 | 0.50 | 0.50 |
| `PLAIN-2860` | BPA Plastic and Male Sexual Dysfunction | 1.00 | 0.50 | 1.00 | 1.00 |
| `PLAIN-2960` | Pharmacists Versus Health Food Store Employees: Who Gives Better Adv | 0.50 | 0.00 | 0.50 | 0.00 |
| `PLAIN-2991` | Cholesterol and Lower Back Pain | 0.00 | 0.50 | 0.50 | 0.00 |
| `PLAIN-3001` | EPIC Findings on Lymphoma | 0.50 | 0.50 | 0.50 | 0.00 |
| `PLAIN-3085` | The Difficulty of Arriving at a Vitamin D Recommendation | 0.50 | 0.00 | 0.00 | 0.00 |
| `PLAIN-3231` | Meat & Multiple Myeloma | 0.00 | 0.12 | 0.12 | 0.50 |
| `PLAIN-441` | Is apple cider vinegar good for you? | 0.40 | 0.60 | 0.40 | 0.80 |
| `PLAIN-771` | bronchiolitis obliterans | 1.00 | 0.67 | 0.67 | 0.67 |
| `PLAIN-407` | Is annatto food coloring safe? | 0.00 | 0.33 | 0.33 | 0.33 |
