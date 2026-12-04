# `rag-gateway` Empirical Retrieval & Audit Report

- **Generated:** 2026-12-04 05:36:06 UTC
- **Dataset:** `eval/datasets/scifact` (5183 documents, 300 queries, `top_k=5`)
- **Evaluation Protocol:** Cold cache (`bypass_cache=true`) per mode for fair retrieval comparison, followed by a dedicated semantic cache replay benchmark.

## 1. Retrieval Strategy Comparison

| Mode | Queries | Recall@5 | MRR@10 | Faithfulness | Citation Grounding | p50 (ms) | p95 (ms) | Avg Retrieve (ms) | Avg Rerank (ms) | Est. Cost / 1k Queries |
|------|--------:|---------:|-------:|-------------:|-------------------:|---------:|---------:|------------------:|----------------:|-----------------------:|
| `bm25` | 300 | 0.444 | 0.320 | 0.932 | 0.998 | 49.60 | 148.35 | 59.43 | 0.00 | $0.1767 |
| `dense` | 300 | 0.432 | 0.353 | 0.936 | 1.000 | 38.94 | 51.23 | 40.39 | 0.00 | $0.1590 |
| `hybrid_rrf` | 300 | 0.492 | 0.404 | 0.937 | 1.000 | 53.47 | 80.83 | 54.06 | 0.00 | $0.1703 |
| `hybrid_rerank` | 300 | 0.561 | 0.500 | 0.937 | 0.999 | 51.39 | 90.17 | 52.96 | 0.34 | $0.1672 |

## 2. Redis Stack Semantic Cache Impact

| Metric | Cold Pass | Warm Semantic Cache Pass | Delta / Speedup |
|--------|----------:|-------------------------:|----------------:|
| p95 End-to-End Latency | 91.58 ms | 0.54 ms | **169.91x faster** |
| Cache Hit Rate | 0.0% | 100.0% | Zero Postgres/LLM hits on warm traffic |

## 3. Empirical Audit Verdict (Complexity vs. Baseline Overhead)

- **Dense-Only Finding:** `dense` Recall@5 (0.432) did not meaningfully outperform `bm25` (0.444, delta=-0.012) at p95 latency 51.23 ms vs 148.35 ms. On exact-term/acronym queries, simple BM25 often matches dense-only retrieval without vector index complexity.
- **Single-Query Hybrid RRF:** `hybrid_rrf` achieved Recall@5=0.492 (delta +0.048 vs `bm25`) and MRR@10=0.404 in a single PostgreSQL CTE round-trip (avg retrieve 54.06 ms).
- **Reranker Justification:** `hybrid_rerank` improved MRR@10 by +0.096 and Recall@5 by +0.069 over `hybrid_rrf` at a cost of +9.34 ms p95 latency (avg rerank stage 0.34 ms).

### Per-Query Divergence Highlights (Top 20 Most Divergent Queries)

| Query ID | Query | `bm25` R@5 | `dense` R@5 | `hybrid_rrf` R@5 | `hybrid_rerank` R@5 |
|----------|-------|-----------:|------------:|-----------------:|--------------------:|
| `3` | 1,000 genomes project enables mapping of genetic sequence variation  | 1.00 | 0.00 | 0.00 | 0.00 |
| `5` | 1/2000 in UK have abnormal PrP positivity. | 1.00 | 0.00 | 1.00 | 1.00 |
| `48` | A total of 1,000 people in the UK are asymptomatic carriers of vCJD  | 0.00 | 0.00 | 1.00 | 1.00 |
| `142` | Autologous transplantation of mesenchymal stem cells causes a higher | 0.00 | 0.00 | 0.00 | 1.00 |
| `143` | Autologous transplantation of mesenchymal stem cells causes fewer op | 0.00 | 1.00 | 1.00 | 1.00 |
| `146` | Autologous transplantation of mesenchymal stem cells has lower rates | 0.00 | 1.00 | 1.00 | 1.00 |
| `185` | Breast cancer development is determined exclusively by genetic facto | 1.00 | 0.00 | 0.00 | 1.00 |
| `212` | CR is associated with higher methylation age. | 0.00 | 1.00 | 1.00 | 1.00 |
| `213` | CRP is not predictive of postoperative mortality following Coronary  | 0.00 | 0.00 | 0.00 | 1.00 |
| `233` | Cell autonomous sex determination in somatic cells does not occur in | 0.00 | 0.00 | 0.00 | 1.00 |
| `236` | Cell autonomous sex determination in somatic cells occurs in Passeri | 0.00 | 1.00 | 0.00 | 1.00 |
| `237` | Cells lacking clpC have a defect in sporulation efficiency in Bacill | 0.00 | 1.00 | 1.00 | 1.00 |
| `239` | Cellular aging closely links to an older appearance. | 1.00 | 0.00 | 1.00 | 0.00 |
| `269` | Cold exposure reduces BAT recruitment. | 0.00 | 0.00 | 1.00 | 1.00 |
| `295` | Crosstalk between dendritic cells (DCs) and innate lymphoid cells (I | 1.00 | 0.00 | 1.00 | 1.00 |
| `298` | Cytochrome c is released from the mitochondrial intermembrane space  | 1.00 | 0.00 | 0.00 | 1.00 |
| `312` | De novo assembly of sequence data has more specific contigs than una | 0.00 | 0.00 | 0.00 | 1.00 |
| `327` | Deletion of αvβ8 does not result in a spontaneous inflammatory pheno | 1.00 | 0.00 | 1.00 | 1.00 |
| `380` | Enhanced early production of inflammatory chemokines improves viral  | 1.00 | 0.00 | 1.00 | 1.00 |
| `415` | Female carriers of the Apolipoprotein E4 (APOE4) allele have increas | 0.00 | 0.00 | 0.00 | 1.00 |
