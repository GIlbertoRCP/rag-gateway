# `rag-gateway` Empirical Retrieval & Audit Report

- **Generated:** 2026-12-05 04:17:59 UTC
- **Backends:** ML=`onnx-bge-small-en-v1.5(pool=1)+onnx-jina-reranker-v1-turbo-en(pool=1)` | LLM=`mock-grounded-llm`
- **Dataset:** `/app/eval/datasets/arguana` (8674 documents, 200 queries, `top_k=5`)
- **Evaluation Protocol:** Cold cache (`bypass_cache=true`) per mode for fair retrieval comparison, followed by a dedicated semantic cache replay benchmark.

## 1. Retrieval Strategy Comparison

| Mode | Queries | nDCG@10 | P@5 | Recall@5 | MRR@10 | Faithfulness | Grounding | Rerank % | p50 (ms) | p95 (ms) | Est. Cost / 1k |
|------|--------:|--------:|----:|---------:|-------:|-------------:|----------:|---------:|---------:|---------:|---------------:|
| `bm25` | 200 | 0.031 | 0.012 | 0.060 | 0.021 | 0.801 | 0.944 | 0.0% | 257.02 | 463.87 | $0.2562 |
| `dense` | 200 | 0.332 | 0.120 | 0.600 | 0.242 | 0.797 | 0.941 | 0.0% | 836.10 | 1136.64 | $0.2395 |
| `hybrid_rrf` | 200 | 0.332 | 0.120 | 0.600 | 0.242 | 0.797 | 0.941 | 0.0% | 774.14 | 1016.32 | $0.2395 |
| `hybrid_rerank` | 200 | 0.314 | 0.115 | 0.575 | 0.226 | 0.803 | 0.946 | 100.0% | 2054.14 | 2709.50 | $0.2389 |
| `hybrid_adaptive` | 200 | 0.336 | 0.122 | 0.610 | 0.243 | 0.794 | 0.940 | 5.5% | 728.58 | 1705.98 | $0.2401 |

## 2. Redis Stack Semantic Cache Impact

| Metric | Cold Pass | Warm Semantic Cache Pass | Delta / Speedup |
|--------|----------:|-------------------------:|----------------:|
| p95 End-to-End Latency | 922.11 ms | 192.51 ms | **4.79x faster** |
| Cache Hit Rate | 0.0% | 100.0% | Zero Postgres/LLM hits on warm traffic |

## 3. Empirical Audit Verdict (Complexity vs. Baseline Overhead)

- **Dense vs. BM25:** `dense` improved Recall@5 by +0.540 over `bm25` (0.600 vs 0.060), demonstrating value on paraphrased/conceptual queries.
- **Weighted Single-Query Hybrid RRF:** `hybrid_rrf` achieved Recall@5=0.600 (delta +0.540 vs `bm25`, +0.000 vs `dense`) and MRR@10=0.242 in a single PostgreSQL CTE round-trip (avg retrieve 740.82 ms).
- **Reranker Overhead Finding:** `hybrid_rerank` incurred an avg rerank stage cost of 1256.50 ms (p95 delta +1693.18 ms vs `hybrid_rrf`) with minimal quality gain over `hybrid_rrf` (Recall@5 delta=-0.025, MRR@10 delta=-0.016).
- **Confidence-Gated Adaptive Router (`hybrid_adaptive`):** Skipped cross-encoder reranking on **94.5%** of queries (rerank rate=5.5%), cutting avg rerank compute by **1174.1 ms/query** (82.45 ms vs 1256.50 ms) and reducing p50 latency from 2054.14 ms -> **728.58 ms** while achieving Recall@5=0.610 (delta +0.035 vs always-on `hybrid_rerank`) and MRR@10=0.243.

### Per-Query Divergence Highlights (Top 20 Most Divergent Queries)

| Query ID | Query | `bm25` R@5 | `dense` R@5 | `hybrid_rrf` R@5 | `hybrid_rerank` R@5 |
|----------|-------|-----------:|------------:|-----------------:|--------------------:|
| `test-environment-aeghhgwpe-pro02a` | Being vegetarian helps the environment  Becoming a vegetarian is an  | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-aeghhgwpe-pro03a` | Vegetarianism is healthier  There are significant health benefits to | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-aeghhgwpe-con03a` | Survival of the fittest  It is natural for human beings to farm, kil | 0.00 | 0.00 | 0.00 | 1.00 |
| `test-environment-aeghhgwpe-con01a` | Humans can choose their own nutrition plan  Humans are omnivores – w | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-assgbatj-pro03a` | It isn’t necessary  We don’t know how we will be able to develop new | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-assgbatj-pro04a` | Most animals can suffer more than some people  It’s possible to thin | 0.00 | 1.00 | 1.00 | 0.00 |
| `test-environment-assgbatj-con02a` | People will die if we don’t do animal testing  Every year, 23 new dr | 0.00 | 1.00 | 1.00 | 0.00 |
| `test-environment-assgbatj-con05a` | Research animals are well treated  Animals used in research generall | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-assgbatj-con04a` | Animal research is only used when it’s needed  EU member states and  | 0.00 | 1.00 | 1.00 | 0.00 |
| `test-environment-aiahwagit-pro02a` | Poaching is becoming more advanced  A stronger, militarised approach | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-aiahwagit-pro05a` | The justice system does not currently work  A major failing in curre | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-aiahwagit-pro04a` | Poaching is linked to terrorism  Stronger protection of animals shou | 0.00 | 1.00 | 1.00 | 0.00 |
| `test-environment-aiahwagit-con02a` | Fewer human deaths  Fewer large beasts will lead to fewer deaths in  | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-aiahwagit-con04a` | Heavy handed approaches do not solve the motivations for poaching  C | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-aiahwagit-con03a` | Legalising the trade of horns, ivory, furs and pelts would be more e | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-aiahwagit-con01a` | African countries have little money to spare  Africa has some of the | 0.00 | 0.00 | 0.00 | 1.00 |
| `test-environment-chbwtlgcc-pro03a` | Failure to reach global accord  The Kyoto Protocol failed to reduce  | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-chbwtlgcc-pro04a` | Consequences of increased GHGs  Increased GHGs in the atmosphere hav | 0.00 | 1.00 | 1.00 | 0.00 |
| `test-environment-chbwtlgcc-con02a` | Earth's Resiliency  All the conclusions about the effects of rising  | 0.00 | 1.00 | 1.00 | 1.00 |
| `test-environment-chbwtlgcc-con03a` | New Technology  Humanity has revolutionized the world repeatedly thr | 0.00 | 1.00 | 1.00 | 1.00 |
