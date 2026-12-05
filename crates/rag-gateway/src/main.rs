#![allow(clippy::result_large_err)]

use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use rag_cache::{RedisBackend, SemanticCacheHit};
use rag_core::cache_guard::check_semantic_cache_safety;
use rag_core::chunker::chunk_document;
use rag_core::citation::verify_citations;
use rag_core::{
    compute_dynamic_rrf_weights, should_trigger_adaptive_rerank, AuditEvent, AuthError, AuthPolicy,
    CachedAnswer, CircuitBreaker, GatewayConfig, MetricsRegistry, Principal, RetrievalMode,
    StageLatenciesMs, TokenBucketLimiter, TokenUsage, TraceContext,
};
use rag_ml::{build_embedder, build_llm, build_reranker, Embedder, LlmGenerator, Reranker};
use rag_proto::v1::query_stream_event::Event as StreamEventKind;
use rag_proto::v1::rag_gateway_server::{RagGateway, RagGatewayServer};
use rag_proto::v1::{
    DeleteDocumentRequest, DeleteDocumentResponse, DocumentSummary, FinalSummary,
    GetAuditSummaryRequest, GetAuditSummaryResponse, GetMetricsRequest, GetMetricsResponse,
    HealthCheckRequest, HealthCheckResponse, IngestRequest, IngestResponse, ListDocumentsRequest,
    ListDocumentsResponse, ModeAuditStats, PurgeTenantRequest, PurgeTenantResponse, QueryRequest,
    QueryResponse, QueryStreamEvent, RetrievalMetadata, TokenDelta,
};
use rag_store::{HybridRrfParams, PgStore, QueryLogInsert};
use rand::Rng;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_stream::wrappers::ReceiverStream;
use tonic::metadata::MetadataValue;
use tonic::transport::{Certificate, Identity, Server, ServerTlsConfig};
use tonic::{Request, Response, Status};
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

#[derive(Clone)]
struct GatewayService {
    cfg: GatewayConfig,
    store: PgStore,
    cache: RedisBackend,
    embedder: Arc<dyn Embedder>,
    reranker: Arc<dyn Reranker>,
    llm: Arc<dyn LlmGenerator>,
    limiter: Arc<TokenBucketLimiter>,
    cache_cb: Arc<CircuitBreaker>,
    auth: Arc<AuthPolicy>,
    metrics: Arc<MetricsRegistry>,
}

impl GatewayService {
    fn resolve_trace_context<T>(req: &Request<T>) -> TraceContext {
        let incoming = req
            .metadata()
            .get("traceparent")
            .and_then(|v| v.to_str().ok());
        TraceContext::from_traceparent_or_new(incoming)
    }

    fn attach_trace_headers<T>(
        resp: &mut Response<T>,
        trace: &TraceContext,
        request_id: Uuid,
        cache_status: Option<&'static str>,
    ) {
        if let Ok(val) = MetadataValue::try_from(trace.to_traceparent().as_str()) {
            resp.metadata_mut().insert("traceparent", val);
        }
        if let Ok(val) = MetadataValue::try_from(request_id.to_string().as_str()) {
            resp.metadata_mut().insert("x-request-id", val);
        }
        if let Some(cs) = cache_status {
            resp.metadata_mut()
                .insert("x-cache-status", MetadataValue::from_static(cs));
        }
    }

    fn resolve_mode(&self, req: &Request<QueryRequest>) -> Result<RetrievalMode, Status> {
        // Header `x-retrieval-mode` takes precedence when explicitly supplied.
        if let Some(raw_hdr) = req.metadata().get("x-retrieval-mode") {
            let hdr_str = raw_hdr.to_str().map_err(|_| {
                Status::invalid_argument("x-retrieval-mode header is not valid ASCII")
            })?;
            return RetrievalMode::from_str(hdr_str).map_err(Status::invalid_argument);
        }
        if let Some(mode) = RetrievalMode::from_proto(req.get_ref().retrieval_mode) {
            return Ok(mode);
        }
        Ok(self.cfg.default_retrieval_mode)
    }

    fn authenticate_request<T>(&self, req: &Request<T>) -> Result<Principal, Status> {
        let presented = if let Some(hdr) = req.metadata().get("x-api-key") {
            Some(
                hdr.to_str()
                    .map_err(|_| Status::unauthenticated("x-api-key header is not valid ASCII"))?,
            )
        } else if let Some(hdr) = req.metadata().get("authorization") {
            let val = hdr
                .to_str()
                .map_err(|_| Status::unauthenticated("authorization header is not valid ASCII"))?;
            val.strip_prefix("Bearer ")
                .or_else(|| val.strip_prefix("bearer "))
                .or(Some(val))
        } else {
            None
        };

        self.auth
            .authenticate(presented)
            .map_err(auth_err_to_status)
    }

    fn resolve_client_id(&self, req: &Request<QueryRequest>, principal: &Principal) -> String {
        let body_id = req.get_ref().client_id.trim();
        if !body_id.is_empty() {
            return body_id.to_string();
        }
        if let Some(label) = principal.audit_identity() {
            return label.to_string();
        }
        "anonymous".to_string()
    }

    fn authorize_tenant<T>(
        &self,
        req: &Request<T>,
        body_tenant: &str,
        principal: &Principal,
    ) -> Result<String, Status> {
        let requested = if let Some(raw_hdr) = req.metadata().get("x-tenant-id") {
            raw_hdr
                .to_str()
                .map_err(|_| Status::invalid_argument("x-tenant-id header is not valid ASCII"))?
        } else {
            body_tenant
        };
        principal
            .authorize_tenant(requested)
            .map_err(auth_err_to_status)
    }

    async fn lookup_cache_guarded(
        &self,
        tenant_id: &str,
        embedding: &[f32],
        mode: RetrievalMode,
        threshold_override: Option<f64>,
    ) -> Option<SemanticCacheHit> {
        if !self.cache_cb.allow_request() {
            self.metrics.record_cache_circuit_bypass();
            return None;
        }
        let timeout = Duration::from_millis(self.cfg.cache_op_timeout_ms);
        match tokio::time::timeout(
            timeout,
            self.cache
                .lookup_semantic_cache(tenant_id, embedding, mode, threshold_override),
        )
        .await
        {
            Ok(Ok(hit)) => {
                self.cache_cb.record_success();
                hit
            }
            Ok(Err(e)) => {
                self.cache_cb.record_failure();
                tracing::warn!(
                    circuit_state = self.cache_cb.state().as_str(),
                    "Redis semantic cache lookup failed; failing open: {e}"
                );
                None
            }
            Err(_) => {
                self.cache_cb.record_failure();
                tracing::warn!(
                    circuit_state = self.cache_cb.state().as_str(),
                    timeout_ms = self.cfg.cache_op_timeout_ms,
                    "Redis semantic cache lookup timed out; failing open"
                );
                None
            }
        }
    }

    async fn store_cache_guarded(
        &self,
        tenant_id: &str,
        query_text: &str,
        embedding: &[f32],
        mode: RetrievalMode,
        payload: &CachedAnswer,
    ) {
        if !self.cache_cb.allow_request() {
            return;
        }
        let timeout = Duration::from_millis(self.cfg.cache_op_timeout_ms);
        match tokio::time::timeout(
            timeout,
            self.cache
                .store_semantic_cache(tenant_id, query_text, embedding, mode, payload),
        )
        .await
        {
            Ok(Ok(())) => self.cache_cb.record_success(),
            Ok(Err(e)) => {
                self.cache_cb.record_failure();
                tracing::warn!(
                    circuit_state = self.cache_cb.state().as_str(),
                    "Redis semantic cache store failed: {e}"
                );
            }
            Err(_) => {
                self.cache_cb.record_failure();
                tracing::warn!(
                    circuit_state = self.cache_cb.state().as_str(),
                    "Redis semantic cache store timed out"
                );
            }
        }
    }

    async fn invalidate_tenant_cache_guarded(&self, tenant_id: &str) -> u64 {
        if !self.cache_cb.allow_request() {
            return 0;
        }
        let timeout = Duration::from_millis(self.cfg.cache_op_timeout_ms.max(500));
        match tokio::time::timeout(timeout, self.cache.invalidate_tenant_cache(tenant_id)).await {
            Ok(Ok(count)) => {
                self.cache_cb.record_success();
                count
            }
            Ok(Err(e)) => {
                self.cache_cb.record_failure();
                tracing::warn!(%tenant_id, "Tenant cache invalidation failed: {e}");
                0
            }
            Err(_) => {
                self.cache_cb.record_failure();
                tracing::warn!(%tenant_id, "Tenant cache invalidation timed out");
                0
            }
        }
    }
}

#[tonic::async_trait]
impl RagGateway for GatewayService {
    async fn query(
        &self,
        request: Request<QueryRequest>,
    ) -> Result<Response<QueryResponse>, Status> {
        let total_start = Instant::now();
        let request_id = Uuid::new_v4();
        let trace = Self::resolve_trace_context(&request);
        let principal = self.authenticate_request(&request)?;
        let tenant_id =
            self.authorize_tenant(&request, &request.get_ref().tenant_id, &principal)?;
        let client_id = self.resolve_client_id(&request, &principal);
        let rate_key = format!("{tenant_id}:{client_id}");

        if !self.limiter.allow(&rate_key) {
            self.metrics.record_rate_limited();
            tracing::warn!(%request_id, %tenant_id, %client_id, "Request rejected by token-bucket rate limiter");
            return Err(Status::resource_exhausted(format!(
                "rate limit exceeded for tenant '{tenant_id}' client '{client_id}'"
            )));
        }

        let mode = self.resolve_mode(&request)?;
        let body = request.into_inner();
        let query_text = body.query.trim().to_string();
        if query_text.is_empty() {
            return Err(Status::invalid_argument("query must not be empty"));
        }
        let top_k = if body.top_k == 0 {
            5usize
        } else {
            (body.top_k as usize).clamp(1, 50)
        };

        let mut latencies = StageLatenciesMs::default();

        // Stage 1: Embed query (needed for semantic cache and dense/hybrid retrieval).
        let embed_start = Instant::now();
        let query_embedding = self
            .embedder
            .embed_query(&query_text)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        latencies.embed_ms = elapsed_ms(embed_start);

        // Stage 2: Redis Stack Semantic Cache Lookup (bypassed when requested or when metadata_filter is active).
        let metadata_filter_json = (!body.metadata_filter.is_empty())
            .then(|| serde_json::to_value(&body.metadata_filter).ok())
            .flatten();
        let effective_bypass_cache = body.bypass_cache || metadata_filter_json.is_some();

        let threshold_override = (body.cache_threshold_override > 0.0
            && body.cache_threshold_override <= 1.0)
            .then_some(body.cache_threshold_override);
        if !effective_bypass_cache {
            let cache_start = Instant::now();
            if let Some(hit) = self
                .lookup_cache_guarded(&tenant_id, &query_embedding, mode, threshold_override)
                .await
            {
                let guard_rejected = if self.cfg.semantic_cache_polarity_guard {
                    check_semantic_cache_safety(&query_text, &hit.cached_query).err()
                } else {
                    None
                };
                if let Some(reason) = guard_rejected {
                    latencies.cache_ms = elapsed_ms(cache_start);
                    tracing::info!(
                        %request_id,
                        similarity = hit.similarity,
                        ?reason,
                        "Semantic cache polarity guard blocked potential false-positive collision"
                    );
                } else {
                    latencies.cache_ms = elapsed_ms(cache_start);
                    latencies.total_ms = elapsed_ms(total_start);

                    let saved_tokens = u64::from(hit.answer.original_prompt_tokens)
                        + u64::from(hit.answer.original_completion_tokens);
                    let saved_cost = hit.answer.original_cost_usd;

                    self.metrics.record_query(
                        true,
                        &latencies,
                        &TokenUsage::default(),
                        saved_tokens,
                        saved_cost,
                    );

                    let retrieved_ids: Vec<String> = hit
                        .answer
                        .retrieved_chunks
                        .iter()
                        .map(|c| c.chunk_id.clone())
                        .collect();
                    let cited_ids: Vec<String> = hit
                        .answer
                        .citations
                        .iter()
                        .map(|c| c.chunk_id.clone())
                        .collect();

                    let log_entry = QueryLogInsert {
                        request_id,
                        tenant_id: tenant_id.clone(),
                        client_id: client_id.clone(),
                        query_text: query_text.clone(),
                        retrieval_mode: mode,
                        cache_hit: true,
                        cache_similarity: hit.similarity,
                        top_k: top_k as i32,
                        retrieved_chunk_ids: retrieved_ids,
                        cited_chunk_ids: cited_ids,
                        grounding_score: hit.answer.citation_grounding_score,
                        latencies: latencies.clone(),
                        token_usage: TokenUsage::default(),
                        sampled_for_audit: false,
                    };

                    let store = self.store.clone();
                    tokio::spawn(async move {
                        if let Err(e) = store.insert_query_log(&log_entry).await {
                            tracing::error!(%request_id, "Failed to persist cache-hit query log: {e}");
                        }
                    });

                    tracing::info!(
                        %request_id,
                        trace_id = %trace.trace_id,
                        %tenant_id,
                        %client_id,
                        mode = %mode,
                        cache_hit = true,
                        similarity = hit.similarity,
                        total_ms = latencies.total_ms,
                        "Served query from Redis semantic cache"
                    );

                    let mut resp = Response::new(QueryResponse {
                        request_id: request_id.to_string(),
                        answer: hit.answer.answer,
                        retrieval_mode_used: mode.to_proto() as i32,
                        cache_hit: true,
                        cache_similarity: hit.similarity,
                        retrieved_chunks: hit
                            .answer
                            .retrieved_chunks
                            .iter()
                            .map(|c| c.to_proto())
                            .collect(),
                        citations: hit.answer.citations.iter().map(|c| c.to_proto()).collect(),
                        citation_grounding_score: hit.answer.citation_grounding_score,
                        invalid_citations: hit.answer.invalid_citations,
                        latencies: Some(latencies.to_proto()),
                        token_usage: Some(TokenUsage::default().to_proto()),
                        sampled_for_audit: false,
                        reranker_triggered: hit.answer.reranker_triggered,
                    });
                    Self::attach_trace_headers(&mut resp, &trace, request_id, Some("HIT"));
                    return Ok(resp);
                }
            } else {
                latencies.cache_ms = elapsed_ms(cache_start);
            }
        }

        // Stage 3: Multi-strategy PostgreSQL retrieval (with query-length-aware dynamic RRF weights).
        let retrieve_start = Instant::now();
        let candidate_pool = (top_k * self.cfg.candidate_pool_multiplier).max(15);
        let (dyn_bm25_w, dyn_dense_w) = compute_dynamic_rrf_weights(
            &query_text,
            self.cfg.rrf_bm25_weight,
            self.cfg.rrf_dense_weight,
        );
        let mut chunks = match mode {
            RetrievalMode::Bm25 => {
                self.store
                    .search_bm25(
                        &tenant_id,
                        &query_text,
                        top_k,
                        metadata_filter_json.as_ref(),
                    )
                    .await
            }
            RetrievalMode::Dense => {
                self.store
                    .search_dense(
                        &tenant_id,
                        &query_embedding,
                        top_k,
                        metadata_filter_json.as_ref(),
                    )
                    .await
            }
            RetrievalMode::HybridRrf => {
                if dyn_bm25_w <= 0.0 {
                    self.store
                        .search_dense(
                            &tenant_id,
                            &query_embedding,
                            top_k,
                            metadata_filter_json.as_ref(),
                        )
                        .await
                } else {
                    self.store
                        .search_hybrid_rrf(
                            &tenant_id,
                            &query_text,
                            &query_embedding,
                            HybridRrfParams {
                                candidate_pool,
                                top_k,
                                rrf_k: self.cfg.rrf_k,
                                bm25_weight: dyn_bm25_w,
                                dense_weight: dyn_dense_w,
                            },
                            metadata_filter_json.as_ref(),
                        )
                        .await
                }
            }
            RetrievalMode::HybridRerank | RetrievalMode::HybridAdaptive => {
                if dyn_bm25_w <= 0.0 {
                    self.store
                        .search_dense(
                            &tenant_id,
                            &query_embedding,
                            candidate_pool,
                            metadata_filter_json.as_ref(),
                        )
                        .await
                } else {
                    self.store
                        .search_hybrid_rrf(
                            &tenant_id,
                            &query_text,
                            &query_embedding,
                            HybridRrfParams {
                                candidate_pool,
                                top_k: candidate_pool,
                                rrf_k: self.cfg.rrf_k,
                                bm25_weight: dyn_bm25_w,
                                dense_weight: dyn_dense_w,
                            },
                            metadata_filter_json.as_ref(),
                        )
                        .await
                }
            }
        }
        .map_err(|e| Status::internal(e.to_string()))?;
        latencies.retrieve_ms = elapsed_ms(retrieve_start);

        // Stage 4: Optional unconditional or confidence-gated adaptive cross-encoder reranking.
        let mut reranker_triggered = false;
        if !chunks.is_empty() {
            match mode {
                RetrievalMode::HybridRerank => {
                    reranker_triggered = true;
                    let rerank_start = Instant::now();
                    chunks = self
                        .reranker
                        .rerank(&query_text, chunks, top_k)
                        .await
                        .map_err(|e| Status::internal(e.to_string()))?;
                    latencies.rerank_ms = elapsed_ms(rerank_start);
                }
                RetrievalMode::HybridAdaptive => {
                    let trigger = should_trigger_adaptive_rerank(
                        &chunks,
                        self.cfg.adaptive_dense_threshold,
                        self.cfg.adaptive_margin_threshold,
                    );
                    self.metrics.record_adaptive_decision(trigger);
                    if trigger {
                        reranker_triggered = true;
                        let rerank_start = Instant::now();
                        chunks = self
                            .reranker
                            .rerank(&query_text, chunks, top_k)
                            .await
                            .map_err(|e| Status::internal(e.to_string()))?;
                        latencies.rerank_ms = elapsed_ms(rerank_start);
                    } else {
                        chunks.truncate(top_k);
                    }
                }
                _ => {}
            }
        }

        // Stage 5: Grounded generation + strict citation verification.
        let gen_start = Instant::now();
        let generation = self
            .llm
            .generate_grounded(&query_text, &chunks)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        latencies.generate_ms = elapsed_ms(gen_start);

        let grounding = verify_citations(&generation.answer, &chunks);
        latencies.total_ms = elapsed_ms(total_start);

        self.metrics
            .record_query(false, &latencies, &generation.token_usage, 0, 0.0);

        let sampled_for_audit =
            !chunks.is_empty() && rand::thread_rng().gen_bool(self.cfg.audit_sample_rate);

        let cached_payload = CachedAnswer {
            answer: generation.answer.clone(),
            retrieved_chunks: chunks.clone(),
            citations: grounding.citations.clone(),
            citation_grounding_score: grounding.grounding_score,
            invalid_citations: grounding.invalid_citations.clone(),
            original_prompt_tokens: generation.token_usage.prompt_tokens,
            original_completion_tokens: generation.token_usage.completion_tokens,
            original_cost_usd: generation.token_usage.estimated_cost_usd,
            reranker_triggered,
        };

        let retrieved_ids: Vec<String> = chunks.iter().map(|c| c.chunk_id.clone()).collect();
        let cited_ids: Vec<String> = grounding
            .citations
            .iter()
            .map(|c| c.chunk_id.clone())
            .collect();

        let log_entry = QueryLogInsert {
            request_id,
            tenant_id: tenant_id.clone(),
            client_id: client_id.clone(),
            query_text: query_text.clone(),
            retrieval_mode: mode,
            cache_hit: false,
            cache_similarity: 0.0,
            top_k: top_k as i32,
            retrieved_chunk_ids: retrieved_ids,
            cited_chunk_ids: cited_ids.clone(),
            grounding_score: grounding.grounding_score,
            latencies: latencies.clone(),
            token_usage: generation.token_usage.clone(),
            sampled_for_audit,
        };

        // Store cache entry synchronously only if not bypassing cache, so subsequent near-duplicate
        // requests immediately benefit; persist Postgres log -> then enqueue audit stream in background
        // (preserving the audit_results -> query_logs foreign key constraint).
        if !effective_bypass_cache && !body.cache_read_only {
            self.store_cache_guarded(
                &tenant_id,
                &query_text,
                &query_embedding,
                mode,
                &cached_payload,
            )
            .await;
        }

        let audit_event = sampled_for_audit.then(|| AuditEvent {
            request_id,
            tenant_id: tenant_id.clone(),
            trace_id: trace.trace_id.clone(),
            query: query_text.clone(),
            retrieval_mode: mode,
            answer: generation.answer.clone(),
            retrieved_chunks: chunks.clone(),
            cited_chunk_ids: cited_ids,
        });

        let store = self.store.clone();
        let cache = self.cache.clone();
        tokio::spawn(async move {
            if let Err(e) = store.insert_query_log(&log_entry).await {
                tracing::error!(%request_id, "Failed to insert query_log: {e}");
                return;
            }
            if let Some(event) = audit_event {
                if let Err(e) = cache.publish_audit_event(&event).await {
                    tracing::error!(%request_id, "Failed to publish audit event to Redis Stream: {e}");
                }
            }
        });

        tracing::info!(
            %request_id,
            trace_id = %trace.trace_id,
            %tenant_id,
            %client_id,
            mode = %mode,
            cache_hit = false,
            grounding_score = grounding.grounding_score,
            total_ms = latencies.total_ms,
            sampled_for_audit,
            "Completed RAG query"
        );

        let mut resp = Response::new(QueryResponse {
            request_id: request_id.to_string(),
            answer: generation.answer,
            retrieval_mode_used: mode.to_proto() as i32,
            cache_hit: false,
            cache_similarity: 0.0,
            retrieved_chunks: chunks.iter().map(|c| c.to_proto()).collect(),
            citations: grounding.citations.iter().map(|c| c.to_proto()).collect(),
            citation_grounding_score: grounding.grounding_score,
            invalid_citations: grounding.invalid_citations,
            latencies: Some(latencies.to_proto()),
            token_usage: Some(generation.token_usage.to_proto()),
            sampled_for_audit,
            reranker_triggered,
        });
        Self::attach_trace_headers(
            &mut resp,
            &trace,
            request_id,
            Some(if effective_bypass_cache {
                "BYPASS"
            } else {
                "MISS"
            }),
        );
        Ok(resp)
    }

    type QueryStreamStream = ReceiverStream<Result<QueryStreamEvent, Status>>;

    async fn query_stream(
        &self,
        request: Request<QueryRequest>,
    ) -> Result<Response<Self::QueryStreamStream>, Status> {
        let total_start = Instant::now();
        let request_id = Uuid::new_v4();
        let trace = Self::resolve_trace_context(&request);
        let principal = self.authenticate_request(&request)?;
        let tenant_id =
            self.authorize_tenant(&request, &request.get_ref().tenant_id, &principal)?;
        let client_id = self.resolve_client_id(&request, &principal);
        let rate_key = format!("{tenant_id}:{client_id}");

        if !self.limiter.allow(&rate_key) {
            self.metrics.record_rate_limited();
            return Err(Status::resource_exhausted(format!(
                "rate limit exceeded for tenant '{tenant_id}' client '{client_id}'"
            )));
        }

        let mode = self.resolve_mode(&request)?;
        let body = request.into_inner();
        let query_text = body.query.trim().to_string();
        if query_text.is_empty() {
            return Err(Status::invalid_argument("query must not be empty"));
        }
        let top_k = if body.top_k == 0 {
            5usize
        } else {
            (body.top_k as usize).clamp(1, 50)
        };

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<QueryStreamEvent, Status>>(32);
        let svc = self.clone();
        let trace_for_stream = trace.clone();

        tokio::spawn(async move {
            let mut latencies = StageLatenciesMs::default();

            // Stage 1: Embed query
            let embed_start = Instant::now();
            let query_embedding = match svc.embedder.embed_query(&query_text).await {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                    return;
                }
            };
            latencies.embed_ms = elapsed_ms(embed_start);

            // Stage 2: Semantic cache check (+ polarity guard; bypassed when metadata_filter is active)
            let metadata_filter_json = (!body.metadata_filter.is_empty())
                .then(|| serde_json::to_value(&body.metadata_filter).ok())
                .flatten();
            let effective_bypass_cache = body.bypass_cache || metadata_filter_json.is_some();

            let threshold_override = (body.cache_threshold_override > 0.0
                && body.cache_threshold_override <= 1.0)
                .then_some(body.cache_threshold_override);

            if !effective_bypass_cache {
                let cache_start = Instant::now();
                if let Some(hit) = svc
                    .lookup_cache_guarded(&tenant_id, &query_embedding, mode, threshold_override)
                    .await
                {
                    let guard_rejected = if svc.cfg.semantic_cache_polarity_guard {
                        check_semantic_cache_safety(&query_text, &hit.cached_query).err()
                    } else {
                        None
                    };
                    if guard_rejected.is_none() {
                        latencies.cache_ms = elapsed_ms(cache_start);

                        let _ = tx
                            .send(Ok(QueryStreamEvent {
                                event: Some(StreamEventKind::Metadata(RetrievalMetadata {
                                    request_id: request_id.to_string(),
                                    retrieval_mode_used: mode.to_proto() as i32,
                                    cache_hit: true,
                                    cache_similarity: hit.similarity,
                                    reranker_triggered: hit.answer.reranker_triggered,
                                    retrieved_chunks: hit
                                        .answer
                                        .retrieved_chunks
                                        .iter()
                                        .map(|c| c.to_proto())
                                        .collect(),
                                    retrieve_phase_ms: elapsed_ms(total_start),
                                })),
                            }))
                            .await;

                        latencies.ttft_ms = elapsed_ms(total_start);
                        let _ = tx
                            .send(Ok(QueryStreamEvent {
                                event: Some(StreamEventKind::Delta(TokenDelta {
                                    text: hit.answer.answer.clone(),
                                    seq: 0,
                                })),
                            }))
                            .await;

                        latencies.total_ms = elapsed_ms(total_start);
                        let saved_tokens = u64::from(hit.answer.original_prompt_tokens)
                            + u64::from(hit.answer.original_completion_tokens);
                        svc.metrics.record_query(
                            true,
                            &latencies,
                            &TokenUsage::default(),
                            saved_tokens,
                            hit.answer.original_cost_usd,
                        );

                        let _ = tx
                            .send(Ok(QueryStreamEvent {
                                event: Some(StreamEventKind::Summary(FinalSummary {
                                    request_id: request_id.to_string(),
                                    citations: hit
                                        .answer
                                        .citations
                                        .iter()
                                        .map(|c| c.to_proto())
                                        .collect(),
                                    citation_grounding_score: hit.answer.citation_grounding_score,
                                    invalid_citations: hit.answer.invalid_citations,
                                    latencies: Some(latencies.to_proto()),
                                    token_usage: Some(TokenUsage::default().to_proto()),
                                    sampled_for_audit: false,
                                })),
                            }))
                            .await;
                        return;
                    }
                }
                latencies.cache_ms = elapsed_ms(cache_start);
            }

            // Stage 3: Retrieval + optional/adaptive reranking (with query-length-aware dynamic RRF weights)
            let retrieve_start = Instant::now();
            let candidate_pool = (top_k * svc.cfg.candidate_pool_multiplier).max(15);
            let (dyn_bm25_w, dyn_dense_w) = compute_dynamic_rrf_weights(
                &query_text,
                svc.cfg.rrf_bm25_weight,
                svc.cfg.rrf_dense_weight,
            );
            let chunks_res = match mode {
                RetrievalMode::Bm25 => {
                    svc.store
                        .search_bm25(
                            &tenant_id,
                            &query_text,
                            top_k,
                            metadata_filter_json.as_ref(),
                        )
                        .await
                }
                RetrievalMode::Dense => {
                    svc.store
                        .search_dense(
                            &tenant_id,
                            &query_embedding,
                            top_k,
                            metadata_filter_json.as_ref(),
                        )
                        .await
                }
                RetrievalMode::HybridRrf => {
                    if dyn_bm25_w <= 0.0 {
                        svc.store
                            .search_dense(
                                &tenant_id,
                                &query_embedding,
                                top_k,
                                metadata_filter_json.as_ref(),
                            )
                            .await
                    } else {
                        svc.store
                            .search_hybrid_rrf(
                                &tenant_id,
                                &query_text,
                                &query_embedding,
                                HybridRrfParams {
                                    candidate_pool,
                                    top_k,
                                    rrf_k: svc.cfg.rrf_k,
                                    bm25_weight: dyn_bm25_w,
                                    dense_weight: dyn_dense_w,
                                },
                                metadata_filter_json.as_ref(),
                            )
                            .await
                    }
                }
                RetrievalMode::HybridRerank | RetrievalMode::HybridAdaptive => {
                    if dyn_bm25_w <= 0.0 {
                        svc.store
                            .search_dense(
                                &tenant_id,
                                &query_embedding,
                                candidate_pool,
                                metadata_filter_json.as_ref(),
                            )
                            .await
                    } else {
                        svc.store
                            .search_hybrid_rrf(
                                &tenant_id,
                                &query_text,
                                &query_embedding,
                                HybridRrfParams {
                                    candidate_pool,
                                    top_k: candidate_pool,
                                    rrf_k: svc.cfg.rrf_k,
                                    bm25_weight: dyn_bm25_w,
                                    dense_weight: dyn_dense_w,
                                },
                                metadata_filter_json.as_ref(),
                            )
                            .await
                    }
                }
            };
            let mut chunks = match chunks_res {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                    return;
                }
            };
            latencies.retrieve_ms = elapsed_ms(retrieve_start);

            let mut reranker_triggered = false;
            if !chunks.is_empty() {
                match mode {
                    RetrievalMode::HybridRerank => {
                        reranker_triggered = true;
                        let r0 = Instant::now();
                        match svc.reranker.rerank(&query_text, chunks, top_k).await {
                            Ok(c) => chunks = c,
                            Err(e) => {
                                let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                                return;
                            }
                        }
                        latencies.rerank_ms = elapsed_ms(r0);
                    }
                    RetrievalMode::HybridAdaptive => {
                        let trigger = should_trigger_adaptive_rerank(
                            &chunks,
                            svc.cfg.adaptive_dense_threshold,
                            svc.cfg.adaptive_margin_threshold,
                        );
                        svc.metrics.record_adaptive_decision(trigger);
                        if trigger {
                            reranker_triggered = true;
                            let r0 = Instant::now();
                            match svc.reranker.rerank(&query_text, chunks, top_k).await {
                                Ok(c) => chunks = c,
                                Err(e) => {
                                    let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                                    return;
                                }
                            }
                            latencies.rerank_ms = elapsed_ms(r0);
                        } else {
                            chunks.truncate(top_k);
                        }
                    }
                    _ => {}
                }
            }

            // Emit retrieval metadata immediately BEFORE LLM generation begins.
            if tx
                .send(Ok(QueryStreamEvent {
                    event: Some(StreamEventKind::Metadata(RetrievalMetadata {
                        request_id: request_id.to_string(),
                        retrieval_mode_used: mode.to_proto() as i32,
                        cache_hit: false,
                        cache_similarity: 0.0,
                        reranker_triggered,
                        retrieved_chunks: chunks.iter().map(|c| c.to_proto()).collect(),
                        retrieve_phase_ms: elapsed_ms(total_start),
                    })),
                }))
                .await
                .is_err()
            {
                return;
            }

            // Stage 4: Stream LLM generation tokens & measure TTFT.
            let gen_start = Instant::now();
            let (delta_tx, mut delta_rx) = tokio::sync::mpsc::channel::<String>(32);
            let llm = Arc::clone(&svc.llm);
            let q_clone = query_text.clone();
            let chunks_clone = chunks.clone();
            let gen_handle = tokio::spawn(async move {
                llm.generate_grounded_stream(&q_clone, &chunks_clone, delta_tx)
                    .await
            });

            let mut seq = 0u32;
            while let Some(piece) = delta_rx.recv().await {
                if seq == 0 {
                    latencies.ttft_ms = elapsed_ms(total_start);
                }
                if tx
                    .send(Ok(QueryStreamEvent {
                        event: Some(StreamEventKind::Delta(TokenDelta { text: piece, seq })),
                    }))
                    .await
                    .is_err()
                {
                    return;
                }
                seq += 1;
            }

            let generation = match gen_handle.await {
                Ok(Ok(g)) => g,
                Ok(Err(e)) => {
                    let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                    return;
                }
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(e.to_string()))).await;
                    return;
                }
            };
            latencies.generate_ms = elapsed_ms(gen_start);
            if latencies.ttft_ms == 0.0 {
                latencies.ttft_ms = elapsed_ms(total_start);
            }

            let grounding = verify_citations(&generation.answer, &chunks);
            latencies.total_ms = elapsed_ms(total_start);

            svc.metrics
                .record_query(false, &latencies, &generation.token_usage, 0, 0.0);

            let sampled_for_audit =
                !chunks.is_empty() && rand::thread_rng().gen_bool(svc.cfg.audit_sample_rate);

            let cached_payload = CachedAnswer {
                answer: generation.answer.clone(),
                retrieved_chunks: chunks.clone(),
                citations: grounding.citations.clone(),
                citation_grounding_score: grounding.grounding_score,
                invalid_citations: grounding.invalid_citations.clone(),
                original_prompt_tokens: generation.token_usage.prompt_tokens,
                original_completion_tokens: generation.token_usage.completion_tokens,
                original_cost_usd: generation.token_usage.estimated_cost_usd,
                reranker_triggered,
            };

            if !effective_bypass_cache && !body.cache_read_only {
                svc.store_cache_guarded(
                    &tenant_id,
                    &query_text,
                    &query_embedding,
                    mode,
                    &cached_payload,
                )
                .await;
            }

            let retrieved_ids: Vec<String> = chunks.iter().map(|c| c.chunk_id.clone()).collect();
            let cited_ids: Vec<String> = grounding
                .citations
                .iter()
                .map(|c| c.chunk_id.clone())
                .collect();

            let log_entry = QueryLogInsert {
                request_id,
                tenant_id: tenant_id.clone(),
                client_id,
                query_text: query_text.clone(),
                retrieval_mode: mode,
                cache_hit: false,
                cache_similarity: 0.0,
                top_k: top_k as i32,
                retrieved_chunk_ids: retrieved_ids,
                cited_chunk_ids: cited_ids.clone(),
                grounding_score: grounding.grounding_score,
                latencies: latencies.clone(),
                token_usage: generation.token_usage.clone(),
                sampled_for_audit,
            };
            let audit_event = sampled_for_audit.then_some(AuditEvent {
                request_id,
                tenant_id,
                trace_id: trace_for_stream.trace_id,
                query: query_text,
                retrieval_mode: mode,
                answer: generation.answer,
                retrieved_chunks: chunks,
                cited_chunk_ids: cited_ids,
            });
            let store = svc.store.clone();
            let cache = svc.cache.clone();
            tokio::spawn(async move {
                if store.insert_query_log(&log_entry).await.is_ok() {
                    if let Some(ev) = audit_event {
                        let _ = cache.publish_audit_event(&ev).await;
                    }
                }
            });

            let _ = tx
                .send(Ok(QueryStreamEvent {
                    event: Some(StreamEventKind::Summary(FinalSummary {
                        request_id: request_id.to_string(),
                        citations: grounding.citations.iter().map(|c| c.to_proto()).collect(),
                        citation_grounding_score: grounding.grounding_score,
                        invalid_citations: grounding.invalid_citations,
                        latencies: Some(latencies.to_proto()),
                        token_usage: Some(generation.token_usage.to_proto()),
                        sampled_for_audit,
                    })),
                }))
                .await;
        });

        let mut resp = Response::new(ReceiverStream::new(rx));
        Self::attach_trace_headers(&mut resp, &trace, request_id, None);
        Ok(resp)
    }

    async fn ingest(
        &self,
        request: Request<IngestRequest>,
    ) -> Result<Response<IngestResponse>, Status> {
        let start = Instant::now();
        let principal = self.authenticate_request(&request)?;
        let tenant_id =
            self.authorize_tenant(&request, &request.get_ref().tenant_id, &principal)?;
        let req = request.into_inner();
        let chunk_size = if req.chunk_size == 0 {
            800usize
        } else {
            req.chunk_size as usize
        };
        let chunk_overlap = if req.chunk_overlap == 0 {
            120usize
        } else {
            req.chunk_overlap as usize
        };

        let mut docs_ingested = 0u32;
        let mut chunks_indexed = 0u32;

        for doc in req.documents {
            let doc_id = doc.doc_id.trim();
            if doc_id.is_empty() || doc.content.trim().is_empty() {
                continue;
            }
            let chunks = chunk_document(doc_id, &doc.content, chunk_size, chunk_overlap);
            if chunks.is_empty() {
                continue;
            }
            let texts: Vec<String> = chunks
                .iter()
                .map(|c| format!("{}\n{}", doc.title, c.content))
                .collect();
            let embeddings = self
                .embedder
                .embed_batch(&texts)
                .await
                .map_err(|e| Status::internal(e.to_string()))?;

            let metadata = serde_json::to_value(&doc.metadata).unwrap_or(serde_json::json!({}));
            let inserted = self
                .store
                .upsert_document_with_chunks(
                    &tenant_id,
                    doc_id,
                    &doc.title,
                    &metadata,
                    &chunks,
                    &embeddings,
                )
                .await
                .map_err(|e| Status::internal(e.to_string()))?;

            docs_ingested += 1;
            chunks_indexed += inserted as u32;
        }

        // Invalidate this tenant's semantic cache when documents are added/updated so stale answers are never served.
        let invalidated = if docs_ingested > 0 {
            self.invalidate_tenant_cache_guarded(&tenant_id).await
        } else {
            0
        };

        let elapsed = elapsed_ms(start);
        tracing::info!(
            %tenant_id,
            docs_ingested,
            chunks_indexed,
            cache_entries_invalidated = invalidated,
            elapsed_ms = elapsed,
            "Completed document ingestion"
        );

        Ok(Response::new(IngestResponse {
            documents_ingested: docs_ingested,
            chunks_indexed,
            elapsed_ms: elapsed,
        }))
    }

    async fn list_documents(
        &self,
        request: Request<ListDocumentsRequest>,
    ) -> Result<Response<ListDocumentsResponse>, Status> {
        let principal = self.authenticate_request(&request)?;
        let tenant_id =
            self.authorize_tenant(&request, &request.get_ref().tenant_id, &principal)?;
        let req = request.into_inner();
        let limit = if req.limit == 0 {
            20usize
        } else {
            (req.limit as usize).clamp(1, 100)
        };
        let offset = req.offset as usize;

        let page = self
            .store
            .list_documents(&tenant_id, limit, offset)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;

        let documents = page
            .documents
            .into_iter()
            .map(|d| {
                let mut meta_map = std::collections::HashMap::new();
                if let Some(obj) = d.metadata.as_object() {
                    for (k, v) in obj {
                        let vs = v
                            .as_str()
                            .map(ToString::to_string)
                            .unwrap_or_else(|| v.to_string());
                        meta_map.insert(k.clone(), vs);
                    }
                }
                DocumentSummary {
                    doc_id: d.doc_id,
                    title: d.title,
                    chunk_count: d.chunk_count,
                    metadata: meta_map,
                    updated_at: d.updated_at,
                }
            })
            .collect();

        Ok(Response::new(ListDocumentsResponse {
            tenant_id,
            total_documents: page.total_documents,
            documents,
        }))
    }

    async fn delete_document(
        &self,
        request: Request<DeleteDocumentRequest>,
    ) -> Result<Response<DeleteDocumentResponse>, Status> {
        let principal = self.authenticate_request(&request)?;
        let tenant_id =
            self.authorize_tenant(&request, &request.get_ref().tenant_id, &principal)?;
        let doc_id = request.into_inner().doc_id.trim().to_string();
        if doc_id.is_empty() {
            return Err(Status::invalid_argument("doc_id must not be empty"));
        }

        let (docs_deleted, chunks_deleted) = self
            .store
            .delete_document(&tenant_id, &doc_id)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;

        let cache_entries_invalidated = if docs_deleted > 0 {
            self.invalidate_tenant_cache_guarded(&tenant_id).await
        } else {
            0
        };

        tracing::info!(
            %tenant_id,
            %doc_id,
            deleted = docs_deleted > 0,
            chunks_deleted,
            cache_entries_invalidated,
            "Completed document deletion"
        );

        Ok(Response::new(DeleteDocumentResponse {
            deleted: docs_deleted > 0,
            chunks_deleted,
            cache_entries_invalidated,
        }))
    }

    async fn purge_tenant(
        &self,
        request: Request<PurgeTenantRequest>,
    ) -> Result<Response<PurgeTenantResponse>, Status> {
        let principal = self.authenticate_request(&request)?;
        let raw_tenant = request.get_ref().tenant_id.trim();
        if raw_tenant.is_empty() {
            return Err(Status::invalid_argument(
                "tenant_id must be explicitly specified for PurgeTenant",
            ));
        }
        let tenant_id = self.authorize_tenant(&request, raw_tenant, &principal)?;

        let (documents_deleted, chunks_deleted, query_logs_deleted) = self
            .store
            .purge_tenant(&tenant_id)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;

        let cache_entries_invalidated = self.invalidate_tenant_cache_guarded(&tenant_id).await;

        tracing::info!(
            %tenant_id,
            documents_deleted,
            chunks_deleted,
            query_logs_deleted,
            cache_entries_invalidated,
            "Completed GDPR tenant purge"
        );

        Ok(Response::new(PurgeTenantResponse {
            documents_deleted,
            chunks_deleted,
            query_logs_deleted,
            cache_entries_invalidated,
        }))
    }

    async fn get_metrics(
        &self,
        request: Request<GetMetricsRequest>,
    ) -> Result<Response<GetMetricsResponse>, Status> {
        let _principal = self.authenticate_request(&request)?;
        let mut snap = self.metrics.snapshot();
        snap.cache_circuit_state = self.cache_cb.state().as_str().to_string();
        Ok(Response::new(snap.to_proto()))
    }

    async fn get_audit_summary(
        &self,
        request: Request<GetAuditSummaryRequest>,
    ) -> Result<Response<GetAuditSummaryResponse>, Status> {
        let principal = self.authenticate_request(&request)?;
        let tenant_id =
            self.authorize_tenant(&request, &request.get_ref().tenant_id, &principal)?;
        let summary = self
            .store
            .audit_summary_by_tenant(&tenant_id)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;

        Ok(Response::new(GetAuditSummaryResponse {
            tenant_id: summary.tenant_id,
            total_audited: summary.total_audited,
            overall_avg_faithfulness: summary.overall_avg_faithfulness,
            overall_avg_citation_coverage: summary.overall_avg_citation_coverage,
            by_mode: summary
                .by_mode
                .into_iter()
                .map(|m| ModeAuditStats {
                    retrieval_mode: m.retrieval_mode,
                    audited_count: m.audited_count,
                    avg_faithfulness: m.avg_faithfulness,
                    avg_citation_coverage: m.avg_citation_coverage,
                    total_unsupported_claims: m.total_unsupported_claims,
                    total_claims: m.total_claims,
                })
                .collect(),
        }))
    }

    async fn health_check(
        &self,
        _request: Request<HealthCheckRequest>,
    ) -> Result<Response<HealthCheckResponse>, Status> {
        let postgres_ok = self.store.ping().await;
        let redis_ok = tokio::time::timeout(Duration::from_secs(1), self.cache.ping())
            .await
            .unwrap_or(false);
        Ok(Response::new(HealthCheckResponse {
            healthy: postgres_ok && redis_ok,
            postgres_ok,
            redis_ok,
            ml_backend: format!(
                "{}+{}",
                self.embedder.backend_name(),
                self.reranker.backend_name()
            ),
            llm_backend: self.llm.backend_name().to_string(),
        }))
    }
}

fn auth_err_to_status(err: AuthError) -> Status {
    match err {
        AuthError::Unauthenticated(msg) => Status::unauthenticated(msg),
        AuthError::PermissionDenied(msg) => Status::permission_denied(msg),
        AuthError::InvalidTenant(msg) => Status::invalid_argument(msg),
    }
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .json()
        .init();

    let cfg = GatewayConfig::from_env();
    let addr: SocketAddr = cfg.bind_addr.parse()?;

    tracing::info!(
        bind_addr = %addr,
        default_mode = %cfg.default_retrieval_mode,
        cache_threshold = cfg.semantic_cache_threshold,
        audit_sample_rate = cfg.audit_sample_rate,
        "Starting rag-gateway gRPC server"
    );

    let store = PgStore::connect(&cfg.database_url, 32).await?;
    store.run_migrations().await?;

    let cache = RedisBackend::connect(
        &cfg.redis_url,
        cfg.semantic_cache_threshold,
        cfg.semantic_cache_ttl_secs,
        cfg.audit_stream_key.clone(),
    )
    .await?;
    cache.ensure_semantic_index().await?;

    let embedder = build_embedder(&cfg)?;
    let reranker = build_reranker(&cfg)?;
    let llm = build_llm(&cfg)?;

    let auth = Arc::new(
        AuthPolicy::from_spec(&cfg.api_keys)
            .map_err(|e| anyhow::anyhow!("invalid API_KEYS configuration: {e}"))?,
    );
    tracing::info!(
        auth_enabled = auth.is_enabled(),
        configured_keys = auth.key_count(),
        "Initialized gRPC API-key & tenant-binding auth policy"
    );

    let service = GatewayService {
        limiter: Arc::new(TokenBucketLimiter::new(
            cfg.rate_limit_capacity,
            cfg.rate_limit_refill_per_sec,
        )),
        cache_cb: Arc::new(CircuitBreaker::new(
            cfg.cache_cb_failure_threshold,
            Duration::from_secs(cfg.cache_cb_cooldown_secs),
        )),
        auth,
        metrics: Arc::new(MetricsRegistry::new()),
        cfg,
        store,
        cache,
        embedder,
        reranker,
        llm,
    };

    if !service.cfg.metrics_bind_addr.trim().is_empty() {
        let metrics_addr: SocketAddr = service.cfg.metrics_bind_addr.parse()?;
        let metrics_reg = Arc::clone(&service.metrics);
        let cache_cb = Arc::clone(&service.cache_cb);
        tokio::spawn(async move {
            if let Err(e) = serve_prometheus_metrics(metrics_addr, metrics_reg, cache_cb).await {
                tracing::error!(%metrics_addr, "Prometheus metrics listener failed: {e}");
            }
        });
    }

    let tls_cert = service.cfg.tls_cert_path.trim().to_string();
    let tls_key = service.cfg.tls_key_path.trim().to_string();
    let tls_client_ca = service.cfg.tls_client_ca_path.trim().to_string();

    let mut server_builder = Server::builder();
    let (tls_enabled, mtls_enabled) = match (tls_cert.is_empty(), tls_key.is_empty()) {
        (true, true) => (false, false),
        (false, false) => {
            let cert = std::fs::read(&tls_cert)
                .map_err(|e| anyhow::anyhow!("failed to read TLS_CERT_PATH '{tls_cert}': {e}"))?;
            let key = std::fs::read(&tls_key)
                .map_err(|e| anyhow::anyhow!("failed to read TLS_KEY_PATH '{tls_key}': {e}"))?;
            let mut tls_cfg = ServerTlsConfig::new().identity(Identity::from_pem(cert, key));
            let mtls = if !tls_client_ca.is_empty() {
                let ca = std::fs::read(&tls_client_ca).map_err(|e| {
                    anyhow::anyhow!("failed to read TLS_CLIENT_CA_PATH '{tls_client_ca}': {e}")
                })?;
                tls_cfg = tls_cfg.client_ca_root(Certificate::from_pem(ca));
                true
            } else {
                false
            };
            server_builder = server_builder.tls_config(tls_cfg)?;
            (true, mtls)
        }
        _ => {
            anyhow::bail!(
                "TLS_CERT_PATH and TLS_KEY_PATH must either both be set or both be empty"
            );
        }
    };

    tracing::info!(
        %addr,
        tls_enabled,
        mtls_enabled,
        "rag-gateway listening for gRPC traffic"
    );

    server_builder
        .add_service(RagGatewayServer::new(service))
        .serve_with_shutdown(addr, shutdown_signal())
        .await?;

    tracing::info!("rag-gateway shut down cleanly");
    Ok(())
}

/// Zero-framework HTTP/1.1 Prometheus scrape endpoint (`GET /metrics`, `GET /healthz`).
async fn serve_prometheus_metrics(
    addr: SocketAddr,
    metrics: Arc<MetricsRegistry>,
    cache_cb: Arc<CircuitBreaker>,
) -> Result<()> {
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(%addr, "Prometheus /metrics scrape endpoint listening");

    loop {
        let (mut socket, _) = listener.accept().await?;
        let metrics = Arc::clone(&metrics);
        let cache_cb = Arc::clone(&cache_cb);
        tokio::spawn(async move {
            let mut buf = [0u8; 1024];
            let Ok(Ok(n)) =
                tokio::time::timeout(Duration::from_secs(2), socket.read(&mut buf)).await
            else {
                return;
            };
            if n == 0 {
                return;
            }
            let req_line = std::str::from_utf8(&buf[..n])
                .unwrap_or("")
                .lines()
                .next()
                .unwrap_or("");
            let path = req_line.split_whitespace().nth(1).unwrap_or("");

            let (status, content_type, body) = match path {
                "/metrics" => {
                    let mut snap = metrics.snapshot();
                    snap.cache_circuit_state = cache_cb.state().as_str().to_string();
                    (
                        "200 OK",
                        "text/plain; version=0.0.4; charset=utf-8",
                        snap.to_prometheus_text(),
                    )
                }
                "/healthz" => ("200 OK", "text/plain; charset=utf-8", "ok\n".to_string()),
                _ => (
                    "404 Not Found",
                    "text/plain; charset=utf-8",
                    "not found\n".to_string(),
                ),
            };

            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(resp.as_bytes()).await;
            let _ = socket.shutdown().await;
        });
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
