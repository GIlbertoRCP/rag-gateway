use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write as _};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use hdrhistogram::Histogram;
use rag_core::RetrievalMode;
use rag_proto::v1::query_stream_event::Event as StreamEventKind;
use rag_proto::v1::rag_gateway_client::RagGatewayClient;
use rag_proto::v1::{
    DeleteDocumentRequest, DocumentInput, GetAuditSummaryRequest, GetMetricsRequest,
    HealthCheckRequest, IngestRequest, ListDocumentsRequest, PurgeTenantRequest, QueryRequest,
};
use serde::Deserialize;
use tonic::metadata::MetadataValue;
use tonic::service::Interceptor;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Identity};
use tonic::{Request, Status};

#[derive(Clone)]
struct ApiKeyInterceptor {
    api_key: Option<MetadataValue<tonic::metadata::Ascii>>,
}

impl Interceptor for ApiKeyInterceptor {
    fn call(&mut self, mut req: Request<()>) -> Result<Request<()>, Status> {
        if let Some(ref key) = self.api_key {
            req.metadata_mut().insert("x-api-key", key.clone());
        }
        Ok(req)
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "ragctl",
    about = "Pure-Rust gRPC CLI & high-concurrency load tester for rag-gateway"
)]
struct Cli {
    /// gRPC endpoint of rag-gateway
    #[arg(
        long,
        env = "RAG_GATEWAY_ADDR",
        default_value = "http://127.0.0.1:50051"
    )]
    addr: String,

    /// Optional API key sent as `x-api-key` gRPC metadata header
    #[arg(long, env = "RAG_API_KEY", default_value = "")]
    api_key: String,

    /// Optional PEM CA certificate to verify the gateway's TLS certificate
    #[arg(long, env = "RAG_TLS_CA_CERT", default_value = "")]
    tls_ca_cert: String,

    /// Optional TLS SNI domain name override (defaults to host from --addr)
    #[arg(long, env = "RAG_TLS_DOMAIN", default_value = "")]
    tls_domain: String,

    /// Optional PEM client certificate for mutual TLS (mTLS)
    #[arg(long, env = "RAG_TLS_CLIENT_CERT", default_value = "")]
    tls_client_cert: String,

    /// Optional PEM client private key for mutual TLS (mTLS)
    #[arg(long, env = "RAG_TLS_CLIENT_KEY", default_value = "")]
    tls_client_key: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Check gateway, PostgreSQL, and Redis health
    Health,

    /// Ingest a BEIR-format (`_id`,`title`,`text`) or standard (`doc_id`,`title`,`content`) JSONL corpus
    Ingest {
        #[arg(short, long)]
        file: PathBuf,
        #[arg(long, default_value_t = 800)]
        chunk_size: u32,
        #[arg(long, default_value_t = 120)]
        chunk_overlap: u32,
        #[arg(long, default_value_t = 25)]
        batch_size: usize,
        #[arg(short = 't', long, default_value = "")]
        tenant: String,
    },

    /// Execute a single RAG query with selectable retrieval strategy
    Query {
        query: String,
        #[arg(short, long, default_value = "hybrid_rrf")]
        mode: String,
        #[arg(short = 'k', long, default_value_t = 5)]
        top_k: u32,
        #[arg(long, default_value_t = false)]
        bypass_cache: bool,
        /// Pass retrieval mode via gRPC metadata header `x-retrieval-mode` instead of body field
        #[arg(long, default_value_t = false)]
        header_mode: bool,
        #[arg(long, default_value = "ragctl-user")]
        client_id: String,
        #[arg(short = 't', long, default_value = "")]
        tenant: String,
        /// Repeatable JSONB metadata filter (`--filter department=engineering --filter year=2025`)
        #[arg(long = "filter")]
        filters: Vec<String>,
        /// Use server-streaming QueryStream RPC (prints retrieved sources first, then streamed tokens + TTFT)
        #[arg(long, default_value_t = false)]
        stream: bool,
    },

    /// Display live cache hit rate, token savings, and per-stage latency percentiles
    Metrics,

    /// Inspect aggregated async faithfulness & citation-coverage audit results for a tenant
    Audits {
        #[arg(short = 't', long, default_value = "")]
        tenant: String,
    },

    /// Delete a single document (and its chunks) for a tenant and invalidate that tenant's cache
    DeleteDoc {
        doc_id: String,
        #[arg(short = 't', long, default_value = "")]
        tenant: String,
    },

    /// List indexed documents (with chunk counts and metadata) for a tenant
    ListDocs {
        #[arg(short = 't', long, default_value = "")]
        tenant: String,
        #[arg(long, default_value_t = 20)]
        limit: u32,
        #[arg(long, default_value_t = 0)]
        offset: u32,
    },

    /// Erase all documents, chunks, query logs, audits, and cached entries for a tenant (GDPR purge)
    PurgeTenant {
        #[arg(short = 't', long)]
        tenant: String,
        /// Required confirmation flag to execute destructive tenant purge
        #[arg(long, default_value_t = false)]
        yes: bool,
    },

    /// Run a high-concurrency gRPC load test and report RPS + HDR p50/p95/p99 latencies
    Bench {
        #[arg(short, long, default_value = "hybrid_rrf")]
        mode: String,
        #[arg(short, long, default_value_t = 16)]
        concurrency: usize,
        #[arg(short, long, default_value_t = 200)]
        requests: usize,
        #[arg(long, default_value_t = false)]
        bypass_cache: bool,
        /// Fraction of requests drawing from a small repeated query pool to exercise semantic cache
        #[arg(long, default_value_t = 0.6)]
        repeat_ratio: f64,
        /// Optional JSONL queries file (BEIR `queries.jsonl`); uses built-in queries if omitted
        #[arg(long)]
        queries_file: Option<PathBuf>,
        #[arg(short = 't', long, default_value = "")]
        tenant: String,
    },
}

#[derive(Deserialize)]
struct RawJsonlDoc {
    #[serde(alias = "_id", alias = "id")]
    doc_id: String,
    #[serde(default)]
    title: String,
    #[serde(alias = "text")]
    content: String,
    #[serde(default)]
    metadata: HashMap<String, String>,
}

#[derive(Deserialize)]
struct RawJsonlQuery {
    #[serde(alias = "query")]
    text: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let api_key_val = if cli.api_key.trim().is_empty() {
        None
    } else {
        Some(
            MetadataValue::try_from(cli.api_key.trim())
                .context("API key must contain valid ASCII characters")?,
        )
    };
    let non_empty_path = |s: &str| {
        let t = s.trim();
        (!t.is_empty()).then(|| PathBuf::from(t))
    };
    let tls_ca = non_empty_path(&cli.tls_ca_cert);
    let tls_dom = (!cli.tls_domain.trim().is_empty()).then_some(cli.tls_domain.trim());
    let tls_cert = non_empty_path(&cli.tls_client_cert);
    let tls_key = non_empty_path(&cli.tls_client_key);

    let tls_config = build_client_tls_config(
        tls_ca.as_deref(),
        tls_dom,
        tls_cert.as_deref(),
        tls_key.as_deref(),
    )?;

    let mut endpoint = Channel::from_shared(cli.addr.clone())?;
    if let Some(ref tls) = tls_config {
        endpoint = endpoint.tls_config(tls.clone())?;
    }
    let channel = endpoint
        .connect()
        .await
        .with_context(|| format!("failed to connect to rag-gateway at {}", cli.addr))?;
    let mut client = RagGatewayClient::with_interceptor(
        channel,
        ApiKeyInterceptor {
            api_key: api_key_val.clone(),
        },
    );

    match cli.command {
        Commands::Health => {
            let resp = client
                .health_check(HealthCheckRequest {})
                .await?
                .into_inner();
            println!("healthy     : {}", resp.healthy);
            println!("postgres_ok : {}", resp.postgres_ok);
            println!("redis_ok    : {}", resp.redis_ok);
            println!("ml_backend  : {}", resp.ml_backend);
            println!("llm_backend : {}", resp.llm_backend);
        }

        Commands::Ingest {
            file,
            chunk_size,
            chunk_overlap,
            batch_size,
            tenant,
        } => {
            let f = File::open(&file)
                .with_context(|| format!("failed to open corpus file {}", file.display()))?;
            let reader = BufReader::new(f);

            let mut batch = Vec::with_capacity(batch_size);
            let mut total_docs = 0u32;
            let mut total_chunks = 0u32;
            let start = Instant::now();

            for (idx, line) in reader.lines().enumerate() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let raw: RawJsonlDoc = serde_json::from_str(trimmed)
                    .with_context(|| format!("invalid JSONL on line {}", idx + 1))?;
                batch.push(DocumentInput {
                    doc_id: raw.doc_id,
                    title: raw.title,
                    content: raw.content,
                    metadata: raw.metadata,
                });

                if batch.len() >= batch_size {
                    let resp = client
                        .ingest(IngestRequest {
                            documents: std::mem::take(&mut batch),
                            chunk_size,
                            chunk_overlap,
                            tenant_id: tenant.clone(),
                        })
                        .await?
                        .into_inner();
                    total_docs += resp.documents_ingested;
                    total_chunks += resp.chunks_indexed;
                }
            }

            if !batch.is_empty() {
                let resp = client
                    .ingest(IngestRequest {
                        documents: batch,
                        chunk_size,
                        chunk_overlap,
                        tenant_id: tenant.clone(),
                    })
                    .await?
                    .into_inner();
                total_docs += resp.documents_ingested;
                total_chunks += resp.chunks_indexed;
            }

            println!(
                "Ingested {total_docs} documents ({total_chunks} chunks) into tenant '{tenant}' in {:.1} ms",
                start.elapsed().as_secs_f64() * 1000.0
            );
        }

        Commands::Query {
            query,
            mode,
            top_k,
            bypass_cache,
            header_mode,
            client_id,
            tenant,
            filters,
            stream,
        } => {
            let parsed_mode = RetrievalMode::from_str(&mode).map_err(anyhow::Error::msg)?;
            let mut metadata_filter = HashMap::new();
            for raw in filters {
                let Some((k, v)) = raw.split_once('=') else {
                    anyhow::bail!("invalid --filter '{raw}'; expected key=value");
                };
                metadata_filter.insert(k.trim().to_string(), v.trim().to_string());
            }
            let mut req = Request::new(QueryRequest {
                query,
                retrieval_mode: if header_mode {
                    0
                } else {
                    parsed_mode.to_proto() as i32
                },
                top_k,
                bypass_cache,
                client_id,
                cache_threshold_override: 0.0,
                cache_read_only: false,
                tenant_id: tenant,
                metadata_filter,
            });
            if header_mode {
                req.metadata_mut().insert(
                    "x-retrieval-mode",
                    MetadataValue::try_from(parsed_mode.as_str())?,
                );
            }

            if stream {
                let mut stream_resp = client.query_stream(req).await?.into_inner();
                let mut printed_answer_hdr = false;
                while let Some(ev) = stream_resp.message().await? {
                    match ev.event {
                        Some(StreamEventKind::Metadata(meta)) => {
                            println!("Request ID   : {}", meta.request_id);
                            println!("Mode Used    : {:?}", meta.retrieval_mode_used);
                            println!(
                                "Cache        : {} (sim={:.4})",
                                if meta.cache_hit { "HIT" } else { "MISS" },
                                meta.cache_similarity
                            );
                            println!("Reranked     : {}", meta.reranker_triggered);
                            println!(
                                "Retrieved    : {} chunk(s) in {:.2} ms",
                                meta.retrieved_chunks.len(),
                                meta.retrieve_phase_ms
                            );
                        }
                        Some(StreamEventKind::Delta(delta)) => {
                            if !printed_answer_hdr {
                                print!("\nAnswer (streamed):\n");
                                printed_answer_hdr = true;
                            }
                            print!("{}", delta.text);
                            let _ = std::io::stdout().flush();
                        }
                        Some(StreamEventKind::Summary(sum)) => {
                            println!("\n");
                            let lat = sum.latencies.unwrap_or_default();
                            let usage = sum.token_usage.unwrap_or_default();
                            println!(
                                "Grounding    : {:.2} ({} valid citations, {} invalid)",
                                sum.citation_grounding_score,
                                sum.citations.len(),
                                sum.invalid_citations.len()
                            );
                            println!("Audit Sample : {}", sum.sampled_for_audit);
                            println!(
                                "Latencies ms : ttft={:.2} | total={:.2} | embed={:.2} cache={:.2} retrieve={:.2} rerank={:.2} generate={:.2}",
                                lat.ttft_ms,
                                lat.total_ms,
                                lat.embed_ms,
                                lat.cache_ms,
                                lat.retrieve_ms,
                                lat.rerank_ms,
                                lat.generate_ms
                            );
                            println!(
                                "Tokens/Cost  : prompt={} completion={} est_cost=${:.6}",
                                usage.prompt_tokens,
                                usage.completion_tokens,
                                usage.estimated_cost_usd
                            );
                            if !sum.citations.is_empty() {
                                println!("\nCitations:");
                                for c in &sum.citations {
                                    println!(
                                        "  - [{}] {} (chars {}..{}): \"{}\"",
                                        c.chunk_id,
                                        c.doc_title,
                                        c.char_start,
                                        c.char_end,
                                        c.snippet
                                    );
                                }
                            }
                        }
                        None => {}
                    }
                }
                return Ok(());
            }

            let resp = client.query(req).await?.into_inner();
            let lat = resp.latencies.unwrap_or_default();
            let usage = resp.token_usage.unwrap_or_default();

            println!("Request ID   : {}", resp.request_id);
            println!("Mode Used    : {:?}", resp.retrieval_mode_used);
            println!(
                "Cache        : {} (sim={:.4})",
                if resp.cache_hit { "HIT" } else { "MISS" },
                resp.cache_similarity
            );
            println!(
                "Grounding    : {:.2} ({} valid citations, {} invalid)",
                resp.citation_grounding_score,
                resp.citations.len(),
                resp.invalid_citations.len()
            );
            println!("Audit Sample : {}", resp.sampled_for_audit);
            println!("Reranked     : {}", resp.reranker_triggered);
            println!(
                "Latencies ms : total={:.2} | embed={:.2} cache={:.2} retrieve={:.2} rerank={:.2} generate={:.2}",
                lat.total_ms,
                lat.embed_ms,
                lat.cache_ms,
                lat.retrieve_ms,
                lat.rerank_ms,
                lat.generate_ms
            );
            println!(
                "Tokens/Cost  : prompt={} completion={} est_cost=${:.6}",
                usage.prompt_tokens, usage.completion_tokens, usage.estimated_cost_usd
            );
            println!("\nAnswer:\n{}\n", resp.answer);

            if !resp.citations.is_empty() {
                println!("Citations:");
                for c in &resp.citations {
                    println!(
                        "  - [{}] {} (chars {}..{}): \"{}\"",
                        c.chunk_id, c.doc_title, c.char_start, c.char_end, c.snippet
                    );
                }
            }
        }

        Commands::DeleteDoc { doc_id, tenant } => {
            let resp = client
                .delete_document(DeleteDocumentRequest {
                    doc_id: doc_id.clone(),
                    tenant_id: tenant.clone(),
                })
                .await?
                .into_inner();
            println!(
                "DeleteDocument(tenant='{}', doc_id='{}'): deleted={}, chunks_deleted={}, cache_entries_invalidated={}",
                tenant, doc_id, resp.deleted, resp.chunks_deleted, resp.cache_entries_invalidated
            );
        }

        Commands::ListDocs {
            tenant,
            limit,
            offset,
        } => {
            let resp = client
                .list_documents(ListDocumentsRequest {
                    tenant_id: tenant,
                    limit,
                    offset,
                })
                .await?
                .into_inner();
            println!(
                "=== Indexed Documents (tenant='{}', total={}, showing={}) ===",
                resp.tenant_id,
                resp.total_documents,
                resp.documents.len()
            );
            for d in &resp.documents {
                let meta_str = if d.metadata.is_empty() {
                    String::new()
                } else {
                    format!(" meta={:?}", d.metadata)
                };
                println!(
                    "  - [{}] {} ({} chunk(s), updated {}){}",
                    d.doc_id, d.title, d.chunk_count, d.updated_at, meta_str
                );
            }
        }

        Commands::PurgeTenant { tenant, yes } => {
            if !yes {
                anyhow::bail!(
                    "refusing destructive purge of tenant '{}' without --yes confirmation flag",
                    tenant
                );
            }
            let resp = client
                .purge_tenant(PurgeTenantRequest {
                    tenant_id: tenant.clone(),
                })
                .await?
                .into_inner();
            println!(
                "PurgeTenant(tenant='{}'): documents_deleted={}, chunks_deleted={}, query_logs_deleted={}, cache_entries_invalidated={}",
                tenant,
                resp.documents_deleted,
                resp.chunks_deleted,
                resp.query_logs_deleted,
                resp.cache_entries_invalidated
            );
        }

        Commands::Audits { tenant } => {
            let resp = client
                .get_audit_summary(GetAuditSummaryRequest { tenant_id: tenant })
                .await?
                .into_inner();
            println!(
                "=== rag-worker Async Faithfulness Audit Summary (tenant='{}') ===",
                resp.tenant_id
            );
            println!("Total Audited Samples  : {}", resp.total_audited);
            println!(
                "Overall Faithfulness   : {:.3}",
                resp.overall_avg_faithfulness
            );
            println!(
                "Overall Citation Cov.  : {:.3}",
                resp.overall_avg_citation_coverage
            );
            if !resp.by_mode.is_empty() {
                println!(
                    "\n  {:<16} {:>8} {:>13} {:>12} {:>18}",
                    "Mode", "Samples", "Faithfulness", "CitationCov", "Unsupported/Total"
                );
                for m in &resp.by_mode {
                    println!(
                        "  {:<16} {:>8} {:>13.3} {:>12.3} {:>10}/{:<7}",
                        m.retrieval_mode,
                        m.audited_count,
                        m.avg_faithfulness,
                        m.avg_citation_coverage,
                        m.total_unsupported_claims,
                        m.total_claims
                    );
                }
            }
        }

        Commands::Metrics => {
            let m = client.get_metrics(GetMetricsRequest {}).await?.into_inner();
            println!("=== rag-gateway Live Metrics ===");
            println!("Total Requests         : {}", m.total_requests);
            println!(
                "Cache Hits / Misses    : {} / {} (hit rate: {:.1}%)",
                m.cache_hits,
                m.cache_misses,
                m.cache_hit_rate * 100.0
            );
            println!("Rate-Limited Requests  : {}", m.rate_limited_requests);
            println!(
                "Tokens Used (in/out)   : {} / {}",
                m.total_prompt_tokens, m.total_completion_tokens
            );
            println!(
                "Est. Saved by Cache    : {} tokens (${:.6})",
                m.estimated_tokens_saved, m.estimated_cost_saved_usd
            );
            println!(
                "Cache Circuit Breaker  : {} ({} fail-open bypasses)",
                m.cache_circuit_state, m.cache_circuit_bypasses
            );
            let adaptive_total = m.adaptive_rerank_triggered + m.adaptive_rerank_skipped;
            if adaptive_total > 0 {
                let trig_pct = m.adaptive_rerank_triggered as f64 / adaptive_total as f64 * 100.0;
                println!(
                    "Adaptive Rerank Gate   : {} triggered / {} skipped ({:.1}% rerank rate)",
                    m.adaptive_rerank_triggered, m.adaptive_rerank_skipped, trig_pct
                );
            }
            println!("\nStage Latencies (ms):");
            println!(
                "  {:<12} {:>10} {:>10} {:>10} {:>8}",
                "Stage", "p50", "p95", "p99", "count"
            );
            for (name, p) in [
                ("embed", m.embed_latency),
                ("cache", m.cache_latency),
                ("retrieve", m.retrieve_latency),
                ("rerank", m.rerank_latency),
                ("generate", m.generate_latency),
                ("ttft", m.ttft_latency),
                ("total", m.total_latency),
            ] {
                let p = p.unwrap_or_default();
                println!(
                    "  {:<12} {:>10.2} {:>10.2} {:>10.2} {:>8}",
                    name, p.p50_ms, p.p95_ms, p.p99_ms, p.count
                );
            }
        }

        Commands::Bench {
            mode,
            concurrency,
            requests,
            bypass_cache,
            repeat_ratio,
            queries_file,
            tenant,
        } => {
            let parsed_mode = RetrievalMode::from_str(&mode).map_err(anyhow::Error::msg)?;
            let query_pool = load_bench_queries(queries_file)?;
            run_load_bench(BenchConfig {
                addr: cli.addr,
                api_key: api_key_val,
                tls_config,
                mode: parsed_mode,
                concurrency: concurrency.max(1),
                total_requests: requests.max(1),
                bypass_cache,
                repeat_ratio: repeat_ratio.clamp(0.0, 1.0),
                query_pool,
                tenant_id: tenant,
            })
            .await?;
        }
    }

    Ok(())
}

fn load_bench_queries(path: Option<PathBuf>) -> Result<Vec<String>> {
    if let Some(p) = path {
        let f = File::open(&p)?;
        let reader = BufReader::new(f);
        let mut out = Vec::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(q) = serde_json::from_str::<RawJsonlQuery>(&line) {
                out.push(q.text);
            }
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }
    Ok(vec![
        "How does Reciprocal Rank Fusion combine BM25 and dense vector rankings?".to_string(),
        "How does Redis semantic caching reduce repeated RAG query latency?".to_string(),
        "Why does HNSW indexing accelerate approximate nearest neighbor search in pgvector?"
            .to_string(),
        "How does PagedAttention reduce KV-cache memory fragmentation during LLM serving?"
            .to_string(),
        "When do cross-encoder rerankers fail to justify their latency overhead?".to_string(),
        "How do Redis Streams consumer groups decouple async faithfulness auditing?".to_string(),
        "What causes silent hallucinations when chunk citations are not strictly verified?"
            .to_string(),
        "How does FlashAttention-2 optimize GPU SRAM tiling for transformer attention?".to_string(),
    ])
}

struct BenchConfig {
    addr: String,
    api_key: Option<MetadataValue<tonic::metadata::Ascii>>,
    tls_config: Option<ClientTlsConfig>,
    mode: RetrievalMode,
    concurrency: usize,
    total_requests: usize,
    bypass_cache: bool,
    repeat_ratio: f64,
    query_pool: Vec<String>,
    tenant_id: String,
}

fn build_client_tls_config(
    ca_cert: Option<&std::path::Path>,
    domain: Option<&str>,
    client_cert: Option<&std::path::Path>,
    client_key: Option<&std::path::Path>,
) -> Result<Option<ClientTlsConfig>> {
    if ca_cert.is_none() && client_cert.is_none() && client_key.is_none() {
        return Ok(None);
    }
    let mut cfg = ClientTlsConfig::new();
    if let Some(ca_path) = ca_cert {
        let pem = std::fs::read(ca_path)
            .with_context(|| format!("failed to read TLS CA cert '{}'", ca_path.display()))?;
        cfg = cfg.ca_certificate(Certificate::from_pem(pem));
    }
    if let Some(dom) = domain {
        if !dom.trim().is_empty() {
            cfg = cfg.domain_name(dom.trim().to_string());
        }
    }
    match (client_cert, client_key) {
        (Some(c), Some(k)) => {
            let cert_pem = std::fs::read(c)
                .with_context(|| format!("failed to read TLS client cert '{}'", c.display()))?;
            let key_pem = std::fs::read(k)
                .with_context(|| format!("failed to read TLS client key '{}'", k.display()))?;
            cfg = cfg.identity(Identity::from_pem(cert_pem, key_pem));
        }
        (None, None) => {}
        _ => anyhow::bail!("--tls-client-cert and --tls-client-key must be provided together"),
    }
    Ok(Some(cfg))
}

async fn run_load_bench(cfg: BenchConfig) -> Result<()> {
    let BenchConfig {
        addr,
        api_key,
        tls_config,
        mode,
        concurrency,
        total_requests,
        bypass_cache,
        repeat_ratio,
        query_pool,
        tenant_id,
    } = cfg;
    let hist = Arc::new(Mutex::new(Histogram::<u64>::new_with_bounds(
        1, 60_000_000, 3,
    )?));
    let completed = Arc::new(AtomicU64::new(0));
    let cache_hits = Arc::new(AtomicU64::new(0));
    let errors = Arc::new(AtomicU64::new(0));
    let next_idx = Arc::new(AtomicU64::new(0));
    let pool = Arc::new(query_pool);

    let hot_size = (pool.len() / 3).max(1);
    let wall_start = Instant::now();
    let mut handles = Vec::with_capacity(concurrency);

    for worker_id in 0..concurrency {
        let addr = addr.clone();
        let api_key = api_key.clone();
        let tls_config = tls_config.clone();
        let tenant_id = tenant_id.clone();
        let hist = Arc::clone(&hist);
        let completed = Arc::clone(&completed);
        let cache_hits = Arc::clone(&cache_hits);
        let errors = Arc::clone(&errors);
        let next_idx = Arc::clone(&next_idx);
        let pool = Arc::clone(&pool);

        handles.push(tokio::spawn(async move {
            let Ok(mut ep) = Channel::from_shared(addr) else {
                errors.fetch_add(1, Ordering::Relaxed);
                return;
            };
            if let Some(tls) = tls_config {
                let Ok(ep_tls) = ep.tls_config(tls) else {
                    errors.fetch_add(1, Ordering::Relaxed);
                    return;
                };
                ep = ep_tls;
            }
            let Ok(channel) = ep.connect().await else {
                errors.fetch_add(1, Ordering::Relaxed);
                return;
            };
            let mut client =
                RagGatewayClient::with_interceptor(channel, ApiKeyInterceptor { api_key });
            loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed) as usize;
                if i >= total_requests {
                    break;
                }
                let use_hot = ((i as f64 * 0.618_033_988_7) % 1.0) < repeat_ratio;
                let q = if use_hot {
                    pool[i % hot_size].clone()
                } else {
                    pool[i % pool.len()].clone()
                };

                let t0 = Instant::now();
                let resp = client
                    .query(QueryRequest {
                        query: q,
                        retrieval_mode: mode.to_proto() as i32,
                        top_k: 5,
                        bypass_cache,
                        client_id: format!("bench-worker-{worker_id}"),
                        cache_threshold_override: 0.0,
                        cache_read_only: false,
                        tenant_id: tenant_id.clone(),
                        metadata_filter: HashMap::new(),
                    })
                    .await;

                match resp {
                    Ok(r) => {
                        let us = (t0.elapsed().as_micros() as u64).clamp(1, 60_000_000);
                        let _ = hist.lock().expect("hist lock").record(us);
                        completed.fetch_add(1, Ordering::Relaxed);
                        if r.into_inner().cache_hit {
                            cache_hits.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Err(_) => {
                        errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.await;
    }

    let elapsed_secs = wall_start.elapsed().as_secs_f64();
    let ok_count = completed.load(Ordering::Relaxed);
    let hit_count = cache_hits.load(Ordering::Relaxed);
    let err_count = errors.load(Ordering::Relaxed);
    let h = hist.lock().expect("hist lock");

    let rps = ok_count as f64 / elapsed_secs.max(1e-6);
    let hit_rate = if ok_count == 0 {
        0.0
    } else {
        hit_count as f64 / ok_count as f64 * 100.0
    };

    println!("=== ragctl gRPC Load Benchmark ===");
    println!("Mode            : {mode}");
    println!("Concurrency     : {concurrency}");
    println!("Bypass Cache    : {bypass_cache}");
    println!("Completed / Err : {ok_count} / {err_count}");
    println!("Wall Time       : {elapsed_secs:.2} s");
    println!("Throughput      : {rps:.1} req/s");
    println!("Cache Hit Rate  : {hit_rate:.1}% ({hit_count}/{ok_count})");
    if !h.is_empty() {
        println!(
            "Latency (ms)    : p50={:.2} | p95={:.2} | p99={:.2} | max={:.2}",
            h.value_at_quantile(0.50) as f64 / 1000.0,
            h.value_at_quantile(0.95) as f64 / 1000.0,
            h.value_at_quantile(0.99) as f64 / 1000.0,
            h.max() as f64 / 1000.0,
        );
    }

    Ok(())
}
