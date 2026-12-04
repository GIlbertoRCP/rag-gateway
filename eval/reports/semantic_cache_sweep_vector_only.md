# `rag-gateway` Semantic Cache Threshold Sweep (vector-only)

- **Generated:** 2026-12-04 21:30:02 UTC
- **ML Backend:** `onnx-bge-small-en-v1.5+onnx-jina-reranker-v1-turbo-en`
- **Pairs Evaluated:** `eval/datasets/cache_pairs.jsonl` (50 total: paraphrases, hard-negative biomedical antonyms/negations/gene-swaps, unrelated)

## 1. Threshold Pareto Frontier (Hit Rate vs. False-Positive Collisions)

| Threshold | Paraphrase Hit Rate (TP) | Hard-Neg Collision Rate (FP) | Unrelated FP | Cache Precision | F1 |
|----------:|-------------------------:|-----------------------------:|-------------:|----------------:|---:|
| `0.82` | 95.0% (19/20) | 100.0% (20/20) | 0/10 | 0.487 | 0.644 |
| `0.85` | 90.0% (18/20) | 100.0% (20/20) | 0/10 | 0.474 | 0.621 |
| `0.88` | 85.0% (17/20) | 100.0% (20/20) | 0/10 | 0.459 | 0.596 |
| `0.90` | 70.0% (14/20) | 95.0% (19/20) | 0/10 | 0.424 | 0.528 |
| `0.92` | 70.0% (14/20) | 85.0% (17/20) | 0/10 | 0.452 | 0.549 |
| `0.94` | 55.0% (11/20) | 70.0% (14/20) | 0/10 | 0.440 | 0.489 |
| `0.96` | 35.0% (7/20) | 60.0% (12/20) | 0/10 | 0.368 | 0.359 |
| `0.98` | 5.0% (1/20) | 30.0% (6/20) | 0/10 | 0.143 | 0.074 |

## 2. Hard-Negative Collisions Observed at `tau = 0.82`

| ID | Failure Type | Cosine Sim | Cached Query | Colliding Hard-Negative Probe |
|----|--------------|-----------:|--------------|-------------------------------|
| `hn-01` | `antonym` | 0.9887 | ALDH1 expression is associated with better breast cancer outcomes. | ALDH1 expression is associated with poorer breast cancer outcomes. |
| `hn-05` | `antonym` | 0.9871 | Cold exposure increases BAT recruitment. | Cold exposure decreases BAT recruitment. |
| `hn-09` | `identifier_swap` | 0.9857 | BRCA1 mutations increase sensitivity to PARP inhibitors like olaparib. | BRCA2 mutations increase sensitivity to PARP inhibitors like olaparib. |
| `hn-14` | `antonym` | 0.9824 | Does vitamin D deficiency increase the risk of developing multiple sclerosis? | Does vitamin D deficiency decrease the risk of developing multiple sclerosis? |
| `hn-10` | `antonym` | 0.9813 | Metformin activates AMPK to reduce hepatic glucose production. | Metformin inhibits AMPK to increase hepatic glucose production. |
| `hn-02` | `antonym` | 0.9805 | Autologous transplantation of mesenchymal stem cells causes fewer opportunistic infections. | Autologous transplantation of mesenchymal stem cells causes more opportunistic infections. |
| `hn-18` | `antonym` | 0.9774 | Enhanced early production of inflammatory chemokines improves viral clearance. | Enhanced early production of inflammatory chemokines worsens viral clearance. |
| `hn-15` | `antonym` | 0.9771 | Female carriers of the Apolipoprotein E4 allele have increased risk for Alzheimer disease. | Female carriers of the Apolipoprotein E4 allele have decreased risk for Alzheimer disease. |
| `hn-06` | `antonym` | 0.9737 | Activation of PPM1D suppresses p53 function. | Inhibition of PPM1D stimulates p53 function. |
| `hn-11` | `antonym` | 0.9733 | IL-6 stimulates C-reactive protein synthesis in hepatocytes. | IL-6 suppresses C-reactive protein synthesis in hepatocytes. |
| `hn-20` | `antonym` | 0.9658 | CHEK2 mutations are associated with elevated breast cancer risk. | CHEK2 mutations are associated with reduced breast cancer risk. |
| `hn-08` | `antonym` | 0.9643 | BRCA1 mutations increase sensitivity to PARP inhibitors like olaparib. | BRCA1 mutations increase resistance to PARP inhibitors like olaparib. |
| `hn-03` | `negation` | 0.9512 | CRP is predictive of postoperative mortality following Coronary Artery Bypass Grafting. | CRP is not predictive of postoperative mortality following Coronary Artery Bypass Grafting. |
| `hn-16` | `identifier_swap` | 0.9439 | A total of 1,000 people in the UK are asymptomatic carriers of vCJD infection. | A total of 30,000 people in the UK are asymptomatic carriers of vCJD infection. |
| `hn-19` | `negation` | 0.9366 | Cells lacking clpC have a defect in sporulation efficiency in Bacillus subtilis. | Cells with clpC have no defect in sporulation efficiency in Bacillus subtilis. |
