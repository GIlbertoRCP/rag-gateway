# `rag-gateway` Empirical Retrieval & Audit Report

- **Generated:** 2026-12-04 21:07:47 UTC
- **Backends:** ML=`onnx-bge-small-en-v1.5+onnx-jina-reranker-v1-turbo-en` | LLM=`mock-grounded-llm`
- **Dataset:** `eval/datasets/scifact` (5183 documents, 300 queries, `top_k=5`)
- **Evaluation Protocol:** Cold cache (`bypass_cache=true`) per mode for fair retrieval comparison, followed by a dedicated semantic cache replay benchmark.

## 1. Retrieval Strategy Comparison

| Mode | Queries | Recall@5 | MRR@10 | Faithfulness | Grounding | Rerank % | p50 (ms) | p95 (ms) | Avg Rerank (ms) | Est. Cost / 1k |
|------|--------:|---------:|-------:|-------------:|----------:|---------:|---------:|---------:|----------------:|---------------:|
| `bm25` | 300 | 0.444 | 0.320 | 0.932 | 0.998 | 0.0% | 54.94 | 139.13 | 0.00 | $0.1767 |
| `dense` | 300 | 0.744 | 0.672 | 0.932 | 0.996 | 0.0% | 47.90 | 53.70 | 0.00 | $0.1608 |
| `hybrid_rrf` | 300 | 0.762 | 0.651 | 0.934 | 0.998 | 0.0% | 60.70 | 88.83 | 0.00 | $0.1646 |
| `hybrid_rerank` | 300 | 0.756 | 0.682 | 0.932 | 0.996 | 100.0% | 297.73 | 413.44 | 236.59 | $0.1611 |
| `hybrid_adaptive` | 300 | 0.766 | 0.699 | 0.933 | 0.996 | 53.0% | 237.95 | 372.74 | 122.39 | $0.1638 |

## 2. Redis Stack Semantic Cache Impact

| Metric | Cold Pass | Warm Semantic Cache Pass | Delta / Speedup |
|--------|----------:|-------------------------:|----------------:|
| p95 End-to-End Latency | 112.00 ms | 10.34 ms | **10.83x faster** |
| Cache Hit Rate | 0.0% | 100.0% | Zero Postgres/LLM hits on warm traffic |

## 3. Empirical Audit Verdict (Complexity vs. Baseline Overhead)

- **Dense vs. BM25:** `dense` improved Recall@5 by +0.299 over `bm25` (0.744 vs 0.444), demonstrating value on paraphrased/conceptual queries.
- **Weighted Single-Query Hybrid RRF:** `hybrid_rrf` achieved Recall@5=0.762 (delta +0.317 vs `bm25`, +0.018 vs `dense`) and MRR@10=0.651 in a single PostgreSQL CTE round-trip (avg retrieve 57.44 ms).
- **Reranker Justification:** `hybrid_rerank` improved MRR@10 by +0.031 and Recall@5 by -0.006 over `hybrid_rrf` at a cost of +324.61 ms p95 latency (avg rerank stage 236.59 ms).
- **Confidence-Gated Adaptive Router (`hybrid_adaptive`):** Skipped cross-encoder reranking on **47.0%** of queries (rerank rate=53.0%), cutting avg rerank compute by **114.2 ms/query** (122.39 ms vs 236.59 ms) and reducing p50 latency from 297.73 ms -> **237.95 ms** while achieving Recall@5=0.766 (delta +0.010 vs always-on `hybrid_rerank`) and MRR@10=0.699.

### Per-Query Divergence Highlights (Top 20 Most Divergent Queries)

| Query ID | Query | `bm25` R@5 | `dense` R@5 | `hybrid_rrf` R@5 | `hybrid_rerank` R@5 |
|----------|-------|-----------:|------------:|-----------------:|--------------------:|
| `48` | A total of 1,000 people in the UK are asymptomatic carriers of vCJD  | 0.00 | 1.00 | 1.00 | 1.00 |
| `51` | ALDH1 expression is associated with better breast cancer outcomes. | 0.00 | 1.00 | 1.00 | 1.00 |
| `53` | ALDH1 expression is associated with poorer prognosis in breast cance | 0.00 | 1.00 | 1.00 | 1.00 |
| `54` | AMP-activated protein kinase (AMPK) activation increases inflammatio | 0.00 | 1.00 | 1.00 | 1.00 |
| `70` | Activation of PPM1D suppresses p53 function. | 0.00 | 1.00 | 1.00 | 1.00 |
| `72` | Activator-inhibitor pairs are provided dorsally by Admpchordin. | 0.00 | 1.00 | 1.00 | 1.00 |
| `75` | Active H. pylori urease has a polymeric structure that compromises t | 0.00 | 1.00 | 1.00 | 1.00 |
| `94` | Albendazole is used to treat lymphatic filariasis. | 0.00 | 1.00 | 1.00 | 1.00 |
| `127` | Arginine 90 in p150n is important for interaction with EB1. | 0.00 | 1.00 | 1.00 | 1.00 |
| `142` | Autologous transplantation of mesenchymal stem cells causes a higher | 0.00 | 1.00 | 1.00 | 1.00 |
| `143` | Autologous transplantation of mesenchymal stem cells causes fewer op | 0.00 | 1.00 | 1.00 | 1.00 |
| `146` | Autologous transplantation of mesenchymal stem cells has lower rates | 0.00 | 1.00 | 1.00 | 1.00 |
| `183` | Bone marrow cells contribute to adult macrophage compartments. | 0.00 | 1.00 | 1.00 | 1.00 |
| `185` | Breast cancer development is determined exclusively by genetic facto | 1.00 | 0.00 | 1.00 | 1.00 |
| `208` | CHEK2 is not associated with breast cancer. | 0.00 | 1.00 | 1.00 | 1.00 |
| `212` | CR is associated with higher methylation age. | 0.00 | 1.00 | 1.00 | 0.00 |
| `213` | CRP is not predictive of postoperative mortality following Coronary  | 0.00 | 0.00 | 1.00 | 0.00 |
| `233` | Cell autonomous sex determination in somatic cells does not occur in | 0.00 | 1.00 | 1.00 | 1.00 |
| `236` | Cell autonomous sex determination in somatic cells occurs in Passeri | 0.00 | 1.00 | 1.00 | 1.00 |
| `237` | Cells lacking clpC have a defect in sporulation efficiency in Bacill | 0.00 | 1.00 | 1.00 | 1.00 |
