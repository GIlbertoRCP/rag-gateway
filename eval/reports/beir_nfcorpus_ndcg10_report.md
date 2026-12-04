# `rag-gateway` Empirical Retrieval & Audit Report

- **Generated:** 2026-12-04 22:33:43 UTC
- **Backends:** ML=`onnx-bge-small-en-v1.5(pool=1)+onnx-jina-reranker-v1-turbo-en(pool=1)` | LLM=`mock-grounded-llm`
- **Dataset:** `eval/datasets/nfcorpus` (3633 documents, 323 queries, `top_k=10`)
- **Evaluation Protocol:** Cold cache (`bypass_cache=true`) per mode for fair retrieval comparison, followed by a dedicated semantic cache replay benchmark.

## 1. Retrieval Strategy Comparison

| Mode | Queries | nDCG@10 | P@5 | Recall@5 | MRR@10 | Faithfulness | Grounding | Rerank % | p50 (ms) | p95 (ms) | Est. Cost / 1k |
|------|--------:|--------:|----:|---------:|-------:|-------------:|----------:|---------:|---------:|---------:|---------------:|
| `bm25` | 323 | 0.213 | 0.213 | 0.086 | 0.373 | 0.843 | 0.945 | 0.0% | 8.62 | 30.05 | $0.2494 |
| `dense` | 323 | 0.313 | 0.324 | 0.126 | 0.545 | 0.894 | 0.998 | 0.0% | 38.81 | 43.49 | $0.2615 |
| `hybrid_rrf` | 323 | 0.314 | 0.323 | 0.128 | 0.533 | 0.895 | 0.999 | 0.0% | 29.10 | 44.38 | $0.2644 |
| `hybrid_rerank` | 323 | 0.331 | 0.332 | 0.135 | 0.566 | 0.888 | 0.997 | 100.0% | 348.67 | 466.18 | $0.2522 |
| `hybrid_adaptive` | 323 | 0.334 | 0.334 | 0.137 | 0.568 | 0.888 | 0.997 | 89.8% | 341.50 | 452.86 | $0.2538 |

## 2. Redis Stack Semantic Cache Impact

| Metric | Cold Pass | Warm Semantic Cache Pass | Delta / Speedup |
|--------|----------:|-------------------------:|----------------:|
| p95 End-to-End Latency | 22.72 ms | 5.48 ms | **4.14x faster** |
| Cache Hit Rate | 0.0% | 100.0% | Zero Postgres/LLM hits on warm traffic |

## 3. Empirical Audit Verdict (Complexity vs. Baseline Overhead)

- **Dense vs. BM25:** `dense` improved Recall@5 by +0.039 over `bm25` (0.126 vs 0.086), demonstrating value on paraphrased/conceptual queries.
- **Weighted Single-Query Hybrid RRF:** `hybrid_rrf` achieved Recall@5=0.128 (delta +0.041 vs `bm25`, +0.002 vs `dense`) and MRR@10=0.533 in a single PostgreSQL CTE round-trip (avg retrieve 26.08 ms).
- **Reranker Justification:** `hybrid_rerank` improved MRR@10 by +0.033 and Recall@5 by +0.007 over `hybrid_rrf` at a cost of +421.79 ms p95 latency (avg rerank stage 316.36 ms).
- **Confidence-Gated Adaptive Router (`hybrid_adaptive`):** Skipped cross-encoder reranking on **10.2%** of queries (rerank rate=89.8%), cutting avg rerank compute by **31.6 ms/query** (284.76 ms vs 316.36 ms) and reducing p50 latency from 348.67 ms -> **341.50 ms** while achieving Recall@5=0.137 (delta +0.002 vs always-on `hybrid_rerank`) and MRR@10=0.568.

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
| `PLAIN-371` | Any update on the scary in vitro avocado data? | 0.00 | 0.50 | 0.50 | 0.00 |
| `PLAIN-2860` | BPA Plastic and Male Sexual Dysfunction | 1.00 | 0.50 | 1.00 | 1.00 |
| `PLAIN-2991` | Cholesterol and Lower Back Pain | 0.00 | 0.50 | 0.50 | 0.00 |
| `PLAIN-3085` | The Difficulty of Arriving at a Vitamin D Recommendation | 0.50 | 0.00 | 0.00 | 0.00 |
| `PLAIN-3231` | Meat & Multiple Myeloma | 0.00 | 0.25 | 0.25 | 0.50 |
| `PLAIN-441` | Is apple cider vinegar good for you? | 0.40 | 0.80 | 0.60 | 0.80 |
| `PLAIN-771` | bronchiolitis obliterans | 1.00 | 0.67 | 0.67 | 0.67 |
| `PLAIN-3131` | Are Avocados Good for You? | 0.17 | 0.50 | 0.50 | 0.33 |
| `PLAIN-407` | Is annatto food coloring safe? | 0.00 | 0.33 | 0.33 | 0.33 |
| `PLAIN-541` | American Dental Association | 0.00 | 0.17 | 0.00 | 0.33 |
