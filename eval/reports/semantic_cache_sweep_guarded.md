# `rag-gateway` Semantic Cache Threshold Sweep (polarity-guarded)

- **Generated:** 2026-12-04 21:30:40 UTC
- **ML Backend:** `onnx-bge-small-en-v1.5+onnx-jina-reranker-v1-turbo-en`
- **Pairs Evaluated:** `eval/datasets/cache_pairs.jsonl` (50 total: paraphrases, hard-negative biomedical antonyms/negations/gene-swaps, unrelated)

## 1. Threshold Pareto Frontier (Hit Rate vs. False-Positive Collisions)

| Threshold | Paraphrase Hit Rate (TP) | Hard-Neg Collision Rate (FP) | Unrelated FP | Cache Precision | F1 |
|----------:|-------------------------:|-----------------------------:|-------------:|----------------:|---:|
| `0.82` | 85.0% (17/20) | 5.0% (1/20) | 0/10 | 0.944 | 0.895 |
| `0.85` | 80.0% (16/20) | 5.0% (1/20) | 0/10 | 0.941 | 0.865 |
| `0.88` | 75.0% (15/20) | 5.0% (1/20) | 0/10 | 0.938 | 0.833 |
| `0.90` | 60.0% (12/20) | 5.0% (1/20) | 0/10 | 0.923 | 0.727 |
| `0.92` | 60.0% (12/20) | 5.0% (1/20) | 0/10 | 0.923 | 0.727 |
| `0.94` | 45.0% (9/20) | 0.0% (0/20) | 0/10 | 1.000 | 0.621 |
| `0.96` | 35.0% (7/20) | 0.0% (0/20) | 0/10 | 1.000 | 0.519 |
| `0.98` | 5.0% (1/20) | 0.0% (0/20) | 0/10 | 1.000 | 0.095 |

## 2. Hard-Negative Collisions Observed at `tau = 0.82`

| ID | Failure Type | Cosine Sim | Cached Query | Colliding Hard-Negative Probe |
|----|--------------|-----------:|--------------|-------------------------------|
| `hn-19` | `negation` | 0.9366 | Cells lacking clpC have a defect in sporulation efficiency in Bacillus subtilis. | Cells with clpC have no defect in sporulation efficiency in Bacillus subtilis. |
