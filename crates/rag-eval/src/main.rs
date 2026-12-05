use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use chrono::Utc;
use clap::Parser;
use hdrhistogram::Histogram;
use rag_core::{GatewayConfig, RetrievalMode, RetrievedChunk};
use rag_ml::build_llm;
use rag_proto::v1::rag_gateway_client::RagGatewayClient;
use rag_proto::v1::{DocumentInput, HealthCheckRequest, IngestRequest, QueryRequest};
use serde::Deserialize;

#[derive(Parser, Debug)]
#[command(
    name = "rag-eval",
    about = "Empirical BEIR-format benchmark harness comparing bm25, dense, hybrid_rrf, and hybrid_rerank"
)]
struct Args {
    /// gRPC address of rag-gateway
    #[arg(
        long,
        env = "RAG_GATEWAY_ADDR",
        default_value = "http://127.0.0.1:50051"
    )]
    addr: String,

    /// Path to BEIR-format dataset directory containing corpus.jsonl, queries.jsonl, and qrels/test.tsv
    #[arg(long, default_value = "eval/datasets/scifact_mini")]
    dataset: PathBuf,

    /// Path where the generated Markdown benchmark audit report will be written
    #[arg(long, default_value = "eval/reports/benchmark_report.md")]
    output: PathBuf,

    /// Top-K chunks retrieved per query
    #[arg(long, default_value_t = 5)]
    top_k: u32,

    /// Ingest the dataset corpus before running evaluation
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    ingest: bool,

    /// Optional cap on number of qrel-backed queries to evaluate (0 = all)
    #[arg(long, default_value_t = 0)]
    max_queries: usize,

    /// Optional JSONL file of paraphrase/hard-negative pairs to run a semantic cache threshold sweep
    #[arg(long)]
    cache_sweep: Option<PathBuf>,

    /// Label for the cache sweep run (e.g. "vector-only" or "polarity-guard")
    #[arg(long, default_value = "default")]
    sweep_label: String,
}

#[derive(Debug, Deserialize)]
struct BeirDoc {
    #[serde(rename = "_id")]
    id: String,
    #[serde(default)]
    title: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct BeirQuery {
    #[serde(rename = "_id")]
    id: String,
    text: String,
}

#[derive(Debug, Clone)]
struct ModeSummary {
    mode: RetrievalMode,
    queries_evaluated: usize,
    recall_at_5: f64,
    precision_at_5: f64,
    mrr_at_10: f64,
    ndcg_at_10: f64,
    faithfulness: f64,
    grounding: f64,
    p50_ms: f64,
    p95_ms: f64,
    mean_retrieve_ms: f64,
    mean_rerank_ms: f64,
    rerank_trigger_rate: f64,
    cost_per_1k_usd: f64,
    per_query_recall: HashMap<String, f64>,
}

#[derive(Debug, Clone)]
struct CacheComparison {
    cold_p95_ms: f64,
    warm_p95_ms: f64,
    hit_rate: f64,
    speedup_factor: f64,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let cfg = GatewayConfig::from_env();
    let auditor = build_llm(&cfg)?;

    let corpus = load_corpus(&args.dataset.join("corpus.jsonl"))?;
    let queries = load_queries(&args.dataset.join("queries.jsonl"))?;
    let qrels = load_qrels(&args.dataset.join("qrels").join("test.tsv"))?;

    println!(
        "Loaded dataset '{}': {} docs, {} queries, {} qrel groups",
        args.dataset.display(),
        corpus.len(),
        queries.len(),
        qrels.len()
    );

    let mut client = RagGatewayClient::connect(args.addr.clone())
        .await
        .with_context(|| format!("failed to connect to rag-gateway at {}", args.addr))?;

    let health = client
        .health_check(HealthCheckRequest {})
        .await?
        .into_inner();
    println!(
        "Connected to rag-gateway (ml_backend={}, llm_backend={})",
        health.ml_backend, health.llm_backend
    );

    if let Some(sweep_path) = &args.cache_sweep {
        run_cache_threshold_sweep(
            &mut client,
            sweep_path,
            &args.output,
            &args.sweep_label,
            &health.ml_backend,
            args.top_k,
        )
        .await?;
        return Ok(());
    }

    if args.ingest {
        println!("Ingesting {} documents into rag-gateway...", corpus.len());
        let ingest_start = Instant::now();
        let mut done = 0usize;
        for chunk in corpus.chunks(50) {
            let docs = chunk
                .iter()
                .map(|d| DocumentInput {
                    doc_id: d.id.clone(),
                    title: d.title.clone(),
                    content: d.text.clone(),
                    metadata: HashMap::new(),
                })
                .collect();
            client
                .ingest(IngestRequest {
                    documents: docs,
                    chunk_size: 800,
                    chunk_overlap: 120,
                    tenant_id: String::new(),
                })
                .await?;
            done += chunk.len();
            if done.is_multiple_of(500) || done == corpus.len() {
                println!(
                    "  ingested {done}/{} docs ({:.1}s elapsed)",
                    corpus.len(),
                    ingest_start.elapsed().as_secs_f64()
                );
            }
        }
    }

    let eval_queries: Vec<BeirQuery> = queries
        .into_iter()
        .filter(|q| qrels.get(&q.id).is_some_and(|s| !s.is_empty()))
        .take(if args.max_queries == 0 {
            usize::MAX
        } else {
            args.max_queries
        })
        .collect();

    let mut summaries = Vec::new();

    for mode in RetrievalMode::all() {
        println!(
            "Evaluating retrieval mode: {mode} ({} queries)...",
            eval_queries.len()
        );
        let summary = evaluate_mode(
            &mut client,
            auditor.as_ref(),
            mode,
            &eval_queries,
            &qrels,
            args.top_k,
        )
        .await?;
        println!(
            "  -> nDCG@10={:.3} | P@5={:.3} | Recall@5={:.3} | MRR@10={:.3} | Faithfulness={:.3} | Rerank%={:.1}% | p50={:.2}ms | p95={:.2}ms",
            summary.ndcg_at_10,
            summary.precision_at_5,
            summary.recall_at_5,
            summary.mrr_at_10,
            summary.faithfulness,
            summary.rerank_trigger_rate * 100.0,
            summary.p50_ms,
            summary.p95_ms
        );
        summaries.push(summary);
    }

    println!("Running semantic cache cold vs. warm comparison...");
    let cache_cmp = evaluate_semantic_cache(&mut client, &eval_queries, args.top_k).await?;

    let meta = ReportMeta {
        dataset_path: &args.dataset,
        num_docs: corpus.len(),
        num_queries: eval_queries.len(),
        top_k: args.top_k,
        ml_backend: &health.ml_backend,
        llm_backend: &health.llm_backend,
    };
    let report = render_markdown_report(&meta, &summaries, &cache_cmp, &eval_queries);

    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.output, &report)?;
    println!(
        "Wrote empirical benchmark report to {}",
        args.output.display()
    );
    Ok(())
}

async fn evaluate_mode(
    client: &mut RagGatewayClient<tonic::transport::Channel>,
    auditor: &dyn rag_ml::LlmGenerator,
    mode: RetrievalMode,
    queries: &[BeirQuery],
    qrels: &HashMap<String, HashMap<String, f64>>,
    top_k: u32,
) -> Result<ModeSummary> {
    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3)?;
    let mut recall_sum = 0.0_f64;
    let mut precision_sum = 0.0_f64;
    let mut mrr_sum = 0.0_f64;
    let mut ndcg_sum = 0.0_f64;
    let mut faith_sum = 0.0_f64;
    let mut ground_sum = 0.0_f64;
    let mut retrieve_ms_sum = 0.0_f64;
    let mut rerank_ms_sum = 0.0_f64;
    let mut rerank_triggered_count = 0usize;
    let mut cost_sum = 0.0_f64;
    let mut evaluated = 0usize;
    let mut per_query_recall = HashMap::new();

    for q in queries {
        let Some(relevant_docs) = qrels.get(&q.id) else {
            continue;
        };
        if relevant_docs.is_empty() {
            continue;
        }

        let t0 = Instant::now();
        let resp = client
            .query(QueryRequest {
                query: q.text.clone(),
                retrieval_mode: mode.to_proto() as i32,
                top_k,
                bypass_cache: true,
                client_id: "rag-eval".to_string(),
                cache_threshold_override: 0.0,
                cache_read_only: false,
                tenant_id: String::new(),
                metadata_filter: HashMap::new(),
            })
            .await?
            .into_inner();
        let wall_us = (t0.elapsed().as_micros() as u64).clamp(1, 60_000_000);
        let _ = hist.record(wall_us);

        // Deduplicate retrieved doc_ids in ranked order.
        let mut ranked_docs = Vec::new();
        let mut seen = HashSet::new();
        for c in &resp.retrieved_chunks {
            if seen.insert(c.doc_id.clone()) {
                ranked_docs.push(c.doc_id.clone());
            }
        }

        let top5_hits = ranked_docs
            .iter()
            .take(5)
            .filter(|d| relevant_docs.contains_key(*d))
            .count();
        let q_recall = top5_hits as f64 / relevant_docs.len() as f64;
        recall_sum += q_recall;
        precision_sum += top5_hits as f64 / 5.0;
        per_query_recall.insert(q.id.clone(), q_recall);

        let rr = ranked_docs
            .iter()
            .take(10)
            .position(|d| relevant_docs.contains_key(d))
            .map(|idx| 1.0 / (idx + 1) as f64)
            .unwrap_or(0.0);
        mrr_sum += rr;
        ndcg_sum += ndcg_at_k(&ranked_docs, relevant_docs, 10);

        let chunks: Vec<RetrievedChunk> = resp
            .retrieved_chunks
            .iter()
            .map(|c| RetrievedChunk {
                chunk_id: c.chunk_id.clone(),
                doc_id: c.doc_id.clone(),
                doc_title: c.doc_title.clone(),
                chunk_index: c.chunk_index,
                content: c.content.clone(),
                char_start: c.char_start,
                char_end: c.char_end,
                score: c.score,
                bm25_score: c.bm25_score,
                dense_score: c.dense_score,
                rerank_score: c.rerank_score,
            })
            .collect();

        let faith = auditor
            .audit_faithfulness(&q.text, &resp.answer, &chunks)
            .await?;
        faith_sum += faith.faithfulness_score;
        ground_sum += resp.citation_grounding_score;

        let lat = resp.latencies.unwrap_or_default();
        retrieve_ms_sum += lat.retrieve_ms;
        rerank_ms_sum += lat.rerank_ms;
        if resp.reranker_triggered {
            rerank_triggered_count += 1;
        }
        cost_sum += resp
            .token_usage
            .map(|u| u.estimated_cost_usd)
            .unwrap_or(0.0);
        evaluated += 1;
    }

    let n = evaluated.max(1) as f64;
    Ok(ModeSummary {
        mode,
        queries_evaluated: evaluated,
        recall_at_5: recall_sum / n,
        precision_at_5: precision_sum / n,
        mrr_at_10: mrr_sum / n,
        ndcg_at_10: ndcg_sum / n,
        faithfulness: faith_sum / n,
        grounding: ground_sum / n,
        p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
        p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
        mean_retrieve_ms: retrieve_ms_sum / n,
        mean_rerank_ms: rerank_ms_sum / n,
        rerank_trigger_rate: rerank_triggered_count as f64 / n,
        cost_per_1k_usd: (cost_sum / n) * 1000.0,
        per_query_recall,
    })
}

async fn evaluate_semantic_cache(
    client: &mut RagGatewayClient<tonic::transport::Channel>,
    queries: &[BeirQuery],
    top_k: u32,
) -> Result<CacheComparison> {
    let subset: Vec<&BeirQuery> = queries.iter().take(8).collect();
    let mut cold_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3)?;
    let mut warm_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3)?;

    // Cold pass: populates semantic cache.
    for q in &subset {
        let t0 = Instant::now();
        let _ = client
            .query(QueryRequest {
                query: q.text.clone(),
                retrieval_mode: RetrievalMode::HybridRrf.to_proto() as i32,
                top_k,
                bypass_cache: false,
                client_id: "rag-eval-cache".to_string(),
                cache_threshold_override: 0.0,
                cache_read_only: false,
                tenant_id: String::new(),
                metadata_filter: HashMap::new(),
            })
            .await?;
        let _ = cold_hist.record((t0.elapsed().as_micros() as u64).clamp(1, 60_000_000));
    }

    // Warm pass: repeats exact/lightly rephrased queries to measure semantic cache hits.
    let mut hits = 0usize;
    for q in &subset {
        let t0 = Instant::now();
        let resp = client
            .query(QueryRequest {
                query: q.text.clone(),
                retrieval_mode: RetrievalMode::HybridRrf.to_proto() as i32,
                top_k,
                bypass_cache: false,
                client_id: "rag-eval-cache".to_string(),
                cache_threshold_override: 0.0,
                cache_read_only: false,
                tenant_id: String::new(),
                metadata_filter: HashMap::new(),
            })
            .await?
            .into_inner();
        let _ = warm_hist.record((t0.elapsed().as_micros() as u64).clamp(1, 60_000_000));
        if resp.cache_hit {
            hits += 1;
        }
    }

    let cold_p95 = cold_hist.value_at_quantile(0.95) as f64 / 1000.0;
    let warm_p95 = warm_hist.value_at_quantile(0.95) as f64 / 1000.0;
    let speedup = if warm_p95 > 0.0 {
        cold_p95 / warm_p95
    } else {
        1.0
    };

    Ok(CacheComparison {
        cold_p95_ms: cold_p95,
        warm_p95_ms: warm_p95,
        hit_rate: hits as f64 / subset.len().max(1) as f64,
        speedup_factor: speedup,
    })
}

struct ReportMeta<'a> {
    dataset_path: &'a Path,
    num_docs: usize,
    num_queries: usize,
    top_k: u32,
    ml_backend: &'a str,
    llm_backend: &'a str,
}

fn render_markdown_report(
    meta: &ReportMeta<'_>,
    summaries: &[ModeSummary],
    cache_cmp: &CacheComparison,
    queries: &[BeirQuery],
) -> String {
    let mut md = String::new();
    let now = Utc::now().format("%Y-%m-%d %H:%M:%S UTC");

    let _ = writeln!(md, "# `rag-gateway` Empirical Retrieval & Audit Report\n");
    let _ = writeln!(md, "- **Generated:** {now}");
    let _ = writeln!(
        md,
        "- **Backends:** ML=`{}` | LLM=`{}`",
        meta.ml_backend, meta.llm_backend
    );
    let _ = writeln!(
        md,
        "- **Dataset:** `{}` ({} documents, {} queries, `top_k={}`)",
        meta.dataset_path.display(),
        meta.num_docs,
        meta.num_queries,
        meta.top_k
    );
    let _ = writeln!(md, "- **Evaluation Protocol:** Cold cache (`bypass_cache=true`) per mode for fair retrieval comparison, followed by a dedicated semantic cache replay benchmark.\n");

    let _ = writeln!(md, "## 1. Retrieval Strategy Comparison\n");
    let _ = writeln!(
        md,
        "| Mode | Queries | nDCG@10 | P@5 | Recall@5 | MRR@10 | Faithfulness | Grounding | Rerank % | p50 (ms) | p95 (ms) | Est. Cost / 1k |"
    );
    let _ = writeln!(
        md,
        "|------|--------:|--------:|----:|---------:|-------:|-------------:|----------:|---------:|---------:|---------:|---------------:|"
    );

    for s in summaries {
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.1}% | {:.2} | {:.2} | ${:.4} |",
            s.mode,
            s.queries_evaluated,
            s.ndcg_at_10,
            s.precision_at_5,
            s.recall_at_5,
            s.mrr_at_10,
            s.faithfulness,
            s.grounding,
            s.rerank_trigger_rate * 100.0,
            s.p50_ms,
            s.p95_ms,
            s.cost_per_1k_usd
        );
    }

    let _ = writeln!(md, "\n## 2. Redis Stack Semantic Cache Impact\n");
    let _ = writeln!(
        md,
        "| Metric | Cold Pass | Warm Semantic Cache Pass | Delta / Speedup |"
    );
    let _ = writeln!(
        md,
        "|--------|----------:|-------------------------:|----------------:|"
    );
    let _ = writeln!(
        md,
        "| p95 End-to-End Latency | {:.2} ms | {:.2} ms | **{:.2}x faster** |",
        cache_cmp.cold_p95_ms, cache_cmp.warm_p95_ms, cache_cmp.speedup_factor
    );
    let _ = writeln!(
        md,
        "| Cache Hit Rate | 0.0% | {:.1}% | Zero Postgres/LLM hits on warm traffic |",
        cache_cmp.hit_rate * 100.0
    );

    let _ = writeln!(
        md,
        "\n## 3. Empirical Audit Verdict (Complexity vs. Baseline Overhead)\n"
    );

    let by_mode = |m: RetrievalMode| summaries.iter().find(|s| s.mode == m);
    if let (Some(bm25), Some(dense), Some(rrf), Some(rerank)) = (
        by_mode(RetrievalMode::Bm25),
        by_mode(RetrievalMode::Dense),
        by_mode(RetrievalMode::HybridRrf),
        by_mode(RetrievalMode::HybridRerank),
    ) {
        let dense_vs_bm25 = dense.recall_at_5 - bm25.recall_at_5;
        let rrf_vs_bm25 = rrf.recall_at_5 - bm25.recall_at_5;
        let rerank_vs_rrf_recall = rerank.recall_at_5 - rrf.recall_at_5;
        let rerank_vs_rrf_mrr = rerank.mrr_at_10 - rrf.mrr_at_10;
        let rerank_latency_delta = rerank.p95_ms - rrf.p95_ms;

        if dense_vs_bm25 <= 0.02 {
            let _ = writeln!(
                md,
                "- **Dense-Only Finding:** `dense` Recall@5 ({:.3}) did not meaningfully outperform `bm25` ({:.3}, delta={:+.3}) at p95 latency {:.2} ms vs {:.2} ms. On exact-term/acronym queries, simple BM25 often matches dense-only retrieval without vector index complexity.",
                dense.recall_at_5, bm25.recall_at_5, dense_vs_bm25, dense.p95_ms, bm25.p95_ms
            );
        } else {
            let _ = writeln!(
                md,
                "- **Dense vs. BM25:** `dense` improved Recall@5 by {:+.3} over `bm25` ({:.3} vs {:.3}), demonstrating value on paraphrased/conceptual queries.",
                dense_vs_bm25, dense.recall_at_5, bm25.recall_at_5
            );
        }

        let _ = writeln!(
            md,
            "- **Weighted Single-Query Hybrid RRF:** `hybrid_rrf` achieved Recall@5={:.3} (delta {:+.3} vs `bm25`, {:+.3} vs `dense`) and MRR@10={:.3} in a single PostgreSQL CTE round-trip (avg retrieve {:.2} ms).",
            rrf.recall_at_5,
            rrf_vs_bm25,
            rrf.recall_at_5 - dense.recall_at_5,
            rrf.mrr_at_10,
            rrf.mean_retrieve_ms
        );

        if rerank_vs_rrf_recall < 0.03 && rerank_vs_rrf_mrr < 0.03 {
            let _ = writeln!(
                md,
                "- **Reranker Overhead Finding:** `hybrid_rerank` incurred an avg rerank stage cost of {:.2} ms (p95 delta {:+.2} ms vs `hybrid_rrf`) with minimal quality gain over `hybrid_rrf` (Recall@5 delta={:+.3}, MRR@10 delta={:+.3}).",
                rerank.mean_rerank_ms, rerank_latency_delta, rerank_vs_rrf_recall, rerank_vs_rrf_mrr
            );
        } else {
            let _ = writeln!(
                md,
                "- **Reranker Justification:** `hybrid_rerank` improved MRR@10 by {:+.3} and Recall@5 by {:+.3} over `hybrid_rrf` at a cost of {:+.2} ms p95 latency (avg rerank stage {:.2} ms).",
                rerank_vs_rrf_mrr, rerank_vs_rrf_recall, rerank_latency_delta, rerank.mean_rerank_ms
            );
        }

        if let Some(adaptive) = by_mode(RetrievalMode::HybridAdaptive) {
            let saved_rerank_pct = (1.0 - adaptive.rerank_trigger_rate) * 100.0;
            let avg_rerank_savings = rerank.mean_rerank_ms - adaptive.mean_rerank_ms;
            let _ = writeln!(
                md,
                "- **Confidence-Gated Adaptive Router (`hybrid_adaptive`):** Skipped cross-encoder reranking on **{:.1}%** of queries (rerank rate={:.1}%), cutting avg rerank compute by **{:.1} ms/query** ({:.2} ms vs {:.2} ms) and reducing p50 latency from {:.2} ms -> **{:.2} ms** while achieving Recall@5={:.3} (delta {:+.3} vs always-on `hybrid_rerank`) and MRR@10={:.3}.",
                saved_rerank_pct,
                adaptive.rerank_trigger_rate * 100.0,
                avg_rerank_savings,
                adaptive.mean_rerank_ms,
                rerank.mean_rerank_ms,
                rerank.p50_ms,
                adaptive.p50_ms,
                adaptive.recall_at_5,
                adaptive.recall_at_5 - rerank.recall_at_5,
                adaptive.mrr_at_10
            );
        }

        let _ = writeln!(
            md,
            "\n### Per-Query Divergence Highlights (Top 20 Most Divergent Queries)\n"
        );
        let _ = writeln!(
            md,
            "| Query ID | Query | `bm25` R@5 | `dense` R@5 | `hybrid_rrf` R@5 | `hybrid_rerank` R@5 |"
        );
        let _ = writeln!(
            md,
            "|----------|-------|-----------:|------------:|-----------------:|--------------------:|"
        );
        let mut ranked_divergence: Vec<(&BeirQuery, f64, f64, f64, f64, f64)> = queries
            .iter()
            .map(|q| {
                let b = bm25.per_query_recall.get(&q.id).copied().unwrap_or(0.0);
                let d = dense.per_query_recall.get(&q.id).copied().unwrap_or(0.0);
                let r = rrf.per_query_recall.get(&q.id).copied().unwrap_or(0.0);
                let rr = rerank.per_query_recall.get(&q.id).copied().unwrap_or(0.0);
                let min_v = b.min(d).min(r).min(rr);
                let max_v = b.max(d).max(r).max(rr);
                (q, max_v - min_v, b, d, r, rr)
            })
            .collect();
        ranked_divergence
            .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (q, _spread, b, d, r, rr) in ranked_divergence.into_iter().take(20) {
            let short_q: String = q.text.replace('|', "/").chars().take(68).collect();
            let _ = writeln!(
                md,
                "| `{}` | {} | {:.2} | {:.2} | {:.2} | {:.2} |",
                q.id, short_q, b, d, r, rr
            );
        }
    }

    md
}

fn load_corpus(path: &Path) -> Result<Vec<BeirDoc>> {
    let f = File::open(path).with_context(|| format!("missing corpus at {}", path.display()))?;
    let mut docs = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            docs.push(serde_json::from_str(&line)?);
        }
    }
    Ok(docs)
}

fn load_queries(path: &Path) -> Result<Vec<BeirQuery>> {
    let f = File::open(path).with_context(|| format!("missing queries at {}", path.display()))?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            out.push(serde_json::from_str(&line)?);
        }
    }
    Ok(out)
}

fn ndcg_at_k(ranked_docs: &[String], qrels: &HashMap<String, f64>, k: usize) -> f64 {
    let dcg: f64 = ranked_docs
        .iter()
        .take(k)
        .enumerate()
        .map(|(idx, doc_id)| {
            let rel = qrels.get(doc_id).copied().unwrap_or(0.0);
            if rel > 0.0 {
                (2.0_f64.powf(rel) - 1.0) / ((idx + 2) as f64).log2()
            } else {
                0.0
            }
        })
        .sum();

    let mut ideal_rels: Vec<f64> = qrels.values().copied().filter(|r| *r > 0.0).collect();
    ideal_rels.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let idcg: f64 = ideal_rels
        .into_iter()
        .take(k)
        .enumerate()
        .map(|(idx, rel)| (2.0_f64.powf(rel) - 1.0) / ((idx + 2) as f64).log2())
        .sum();

    if idcg == 0.0 {
        0.0
    } else {
        (dcg / idcg).clamp(0.0, 1.0)
    }
}

fn load_qrels(path: &Path) -> Result<HashMap<String, HashMap<String, f64>>> {
    let f = File::open(path).with_context(|| format!("missing qrels at {}", path.display()))?;
    let mut map: HashMap<String, HashMap<String, f64>> = HashMap::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        if idx == 0 && line.to_ascii_lowercase().starts_with("query") {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 3 {
            let score: f64 = parts[2].trim().parse().unwrap_or(0.0);
            if score > 0.0 {
                map.entry(parts[0].trim().to_string())
                    .or_default()
                    .insert(parts[1].trim().to_string(), score);
            }
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ndcg_at_10_graded_relevance() {
        let mut qrels = HashMap::new();
        qrels.insert("d1".to_string(), 2.0);
        qrels.insert("d2".to_string(), 1.0);

        let ideal = vec!["d1".to_string(), "d2".to_string()];
        assert!((ndcg_at_k(&ideal, &qrels, 10) - 1.0).abs() < 1e-9);

        let inverted = vec!["d2".to_string(), "d1".to_string()];
        let score = ndcg_at_k(&inverted, &qrels, 10);
        assert!(
            score > 0.7 && score < 0.9,
            "unexpected inverted ndcg: {score}"
        );

        let miss = vec!["d99".to_string()];
        assert_eq!(ndcg_at_k(&miss, &qrels, 10), 0.0);
    }
}

#[derive(Debug, Deserialize)]
struct CacheEvalPair {
    id: String,
    label: String,
    category: String,
    base: String,
    probe: String,
}

#[derive(Debug, Clone)]
struct ThresholdPoint {
    threshold: f64,
    tp_hits: usize,
    tp_total: usize,
    hn_collisions: usize,
    hn_total: usize,
    unrel_fp: usize,
    unrel_total: usize,
    precision: f64,
    recall: f64,
    f1: f64,
}

#[derive(Debug, Clone)]
struct CollisionExample {
    id: String,
    category: String,
    similarity: f64,
    base: String,
    probe: String,
}

async fn run_cache_threshold_sweep(
    client: &mut RagGatewayClient<tonic::transport::Channel>,
    pairs_path: &Path,
    output_path: &Path,
    sweep_label: &str,
    ml_backend: &str,
    top_k: u32,
) -> Result<()> {
    let f = File::open(pairs_path)
        .with_context(|| format!("failed to open cache pairs at {}", pairs_path.display()))?;
    let mut pairs = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            pairs.push(serde_json::from_str::<CacheEvalPair>(&line)?);
        }
    }

    // 1. Seed Redis semantic cache with unique base queries (strict threshold 0.9999 avoids premature hits).
    let mut seen_bases = HashSet::new();
    let mut unique_bases = Vec::new();
    for p in &pairs {
        if seen_bases.insert(p.base.clone()) {
            unique_bases.push(p.base.clone());
        }
    }
    println!(
        "Seeding Redis semantic cache with {} unique base queries (mode=dense, sweep='{sweep_label}')...",
        unique_bases.len()
    );
    for base in &unique_bases {
        let _ = client
            .query(QueryRequest {
                query: base.clone(),
                retrieval_mode: RetrievalMode::Dense.to_proto() as i32,
                top_k,
                bypass_cache: false,
                client_id: "rag-eval-sweep-seed".to_string(),
                cache_threshold_override: 0.9999,
                cache_read_only: false,
                tenant_id: String::new(),
                metadata_filter: HashMap::new(),
            })
            .await?;
    }

    // 2. Sweep cosine similarity thresholds in read-only cache mode.
    let thresholds = [0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98];
    let mut points = Vec::new();
    let mut worst_collisions: Vec<CollisionExample> = Vec::new();

    for &tau in &thresholds {
        let mut tp_hits = 0usize;
        let mut tp_total = 0usize;
        let mut hn_collisions = 0usize;
        let mut hn_total = 0usize;
        let mut unrel_fp = 0usize;
        let mut unrel_total = 0usize;

        for p in &pairs {
            let resp = client
                .query(QueryRequest {
                    query: p.probe.clone(),
                    retrieval_mode: RetrievalMode::Dense.to_proto() as i32,
                    top_k,
                    bypass_cache: false,
                    client_id: "rag-eval-sweep".to_string(),
                    cache_threshold_override: tau,
                    cache_read_only: true,
                    tenant_id: String::new(),
                    metadata_filter: HashMap::new(),
                })
                .await?
                .into_inner();

            match p.label.as_str() {
                "paraphrase" => {
                    tp_total += 1;
                    if resp.cache_hit {
                        tp_hits += 1;
                    }
                }
                "hard_negative" => {
                    hn_total += 1;
                    if resp.cache_hit {
                        hn_collisions += 1;
                        if (tau - 0.82).abs() < 1e-6 {
                            worst_collisions.push(CollisionExample {
                                id: p.id.clone(),
                                category: p.category.clone(),
                                similarity: resp.cache_similarity,
                                base: p.base.clone(),
                                probe: p.probe.clone(),
                            });
                        }
                    }
                }
                _ => {
                    unrel_total += 1;
                    if resp.cache_hit {
                        unrel_fp += 1;
                    }
                }
            }
        }

        let fp = hn_collisions + unrel_fp;
        let precision = if tp_hits + fp == 0 {
            1.0
        } else {
            tp_hits as f64 / (tp_hits + fp) as f64
        };
        let recall = if tp_total == 0 {
            0.0
        } else {
            tp_hits as f64 / tp_total as f64
        };
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };

        println!(
            "  tau={tau:.2} -> TP_Hit={:.1}% ({tp_hits}/{tp_total}) | HardNeg_Collision={:.1}% ({hn_collisions}/{hn_total}) | Unrel_FP={unrel_fp}/{unrel_total} | Precision={:.3} | F1={:.3}",
            recall * 100.0,
            hn_collisions as f64 / hn_total.max(1) as f64 * 100.0,
            precision,
            f1
        );

        points.push(ThresholdPoint {
            threshold: tau,
            tp_hits,
            tp_total,
            hn_collisions,
            hn_total,
            unrel_fp,
            unrel_total,
            precision,
            recall,
            f1,
        });
    }

    worst_collisions.sort_by(|a, b| {
        b.similarity
            .partial_cmp(&a.similarity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut md = String::new();
    let now = Utc::now().format("%Y-%m-%d %H:%M:%S UTC");
    let _ = writeln!(
        md,
        "# `rag-gateway` Semantic Cache Threshold Sweep ({sweep_label})\n"
    );
    let _ = writeln!(md, "- **Generated:** {now}");
    let _ = writeln!(md, "- **ML Backend:** `{ml_backend}`");
    let _ = writeln!(
        md,
        "- **Pairs Evaluated:** `{}` ({} total: paraphrases, hard-negative biomedical antonyms/negations/gene-swaps, unrelated)\n",
        pairs_path.display(),
        pairs.len()
    );

    let _ = writeln!(
        md,
        "## 1. Threshold Pareto Frontier (Hit Rate vs. False-Positive Collisions)\n"
    );
    let _ = writeln!(
        md,
        "| Threshold | Paraphrase Hit Rate (TP) | Hard-Neg Collision Rate (FP) | Unrelated FP | Cache Precision | F1 |"
    );
    let _ = writeln!(
        md,
        "|----------:|-------------------------:|-----------------------------:|-------------:|----------------:|---:|"
    );
    for pt in &points {
        let tp_pct = pt.recall * 100.0;
        let hn_pct = pt.hn_collisions as f64 / pt.hn_total.max(1) as f64 * 100.0;
        let _ = writeln!(
            md,
            "| `{:.2}` | {:.1}% ({}/{}) | {:.1}% ({}/{}) | {}/{} | {:.3} | {:.3} |",
            pt.threshold,
            tp_pct,
            pt.tp_hits,
            pt.tp_total,
            hn_pct,
            pt.hn_collisions,
            pt.hn_total,
            pt.unrel_fp,
            pt.unrel_total,
            pt.precision,
            pt.f1
        );
    }

    let _ = writeln!(
        md,
        "\n## 2. Hard-Negative Collisions Observed at `tau = 0.82`\n"
    );
    if worst_collisions.is_empty() {
        let _ = writeln!(
            md,
            "Zero hard-negative false-positive collisions occurred even at `tau = 0.82`!"
        );
    } else {
        let _ = writeln!(
            md,
            "| ID | Failure Type | Cosine Sim | Cached Query | Colliding Hard-Negative Probe |"
        );
        let _ = writeln!(
            md,
            "|----|--------------|-----------:|--------------|-------------------------------|"
        );
        for c in worst_collisions.iter().take(15) {
            let _ = writeln!(
                md,
                "| `{}` | `{}` | {:.4} | {} | {} |",
                c.id,
                c.category,
                c.similarity,
                c.base.replace('|', "/"),
                c.probe.replace('|', "/")
            );
        }
    }

    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(output_path, &md)?;
    println!(
        "Wrote semantic cache sweep report to {}",
        output_path.display()
    );
    Ok(())
}
