use std::env;
use std::str::FromStr;

use crate::types::RetrievalMode;

#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub bind_addr: String,
    pub metrics_bind_addr: String,
    pub api_keys: String,
    pub tls_cert_path: String,
    pub tls_key_path: String,
    pub tls_client_ca_path: String,
    pub database_url: String,
    pub redis_url: String,
    pub default_retrieval_mode: RetrievalMode,
    pub semantic_cache_threshold: f64,
    pub semantic_cache_ttl_secs: u64,
    pub semantic_cache_polarity_guard: bool,
    pub cache_cb_failure_threshold: u32,
    pub cache_cb_cooldown_secs: u64,
    pub cache_op_timeout_ms: u64,
    pub rrf_k: f64,
    pub rrf_bm25_weight: f64,
    pub rrf_dense_weight: f64,
    pub adaptive_dense_threshold: f64,
    pub adaptive_margin_threshold: f64,
    pub candidate_pool_multiplier: usize,
    pub rate_limit_capacity: f64,
    pub rate_limit_refill_per_sec: f64,
    pub audit_sample_rate: f64,
    pub audit_stream_key: String,
    pub audit_dlq_stream_key: String,
    pub audit_consumer_group: String,
    pub audit_consumer_name: String,
    pub audit_reclaim_idle_ms: u64,
    pub audit_max_retries: u32,
    pub embedder_backend: String,
    pub reranker_backend: String,
    pub reranker_model: String,
    pub onnx_embedder_pool_size: usize,
    pub onnx_reranker_pool_size: usize,
    pub llm_backend: String,
    pub llm_base_url: String,
    pub llm_api_key: String,
    pub llm_model: String,
    pub llm_prompt_cost_per_1m: f64,
    pub llm_completion_cost_per_1m: f64,
    pub embedding_base_url: String,
    pub embedding_api_key: String,
    pub embedding_model: String,
}

impl GatewayConfig {
    pub fn from_env() -> Self {
        Self {
            bind_addr: env_str("GATEWAY_BIND_ADDR", "0.0.0.0:50051"),
            metrics_bind_addr: env_str("METRICS_BIND_ADDR", "0.0.0.0:9090"),
            api_keys: env_str("API_KEYS", ""),
            tls_cert_path: env_str("TLS_CERT_PATH", ""),
            tls_key_path: env_str("TLS_KEY_PATH", ""),
            tls_client_ca_path: env_str("TLS_CLIENT_CA_PATH", ""),
            database_url: env_str(
                "DATABASE_URL",
                "postgres://rag:rag_password@localhost:5432/rag_gateway",
            ),
            redis_url: env_str("REDIS_URL", "redis://localhost:6379"),
            default_retrieval_mode: env::var("DEFAULT_RETRIEVAL_MODE")
                .ok()
                .and_then(|v| RetrievalMode::from_str(&v).ok())
                .unwrap_or(RetrievalMode::HybridRrf),
            semantic_cache_threshold: env_f64("SEMANTIC_CACHE_THRESHOLD", 0.92),
            semantic_cache_ttl_secs: env_u64("SEMANTIC_CACHE_TTL_SECS", 3600),
            semantic_cache_polarity_guard: env_bool("SEMANTIC_CACHE_POLARITY_GUARD", true),
            cache_cb_failure_threshold: env_u64("CACHE_CB_FAILURE_THRESHOLD", 3) as u32,
            cache_cb_cooldown_secs: env_u64("CACHE_CB_COOLDOWN_SECS", 10),
            cache_op_timeout_ms: env_u64("CACHE_OP_TIMEOUT_MS", 150),
            rrf_k: env_f64("RRF_K", 60.0),
            rrf_bm25_weight: env_f64("RRF_BM25_WEIGHT", 0.25),
            rrf_dense_weight: env_f64("RRF_DENSE_WEIGHT", 0.75),
            adaptive_dense_threshold: env_f64("ADAPTIVE_DENSE_THRESHOLD", 0.76),
            adaptive_margin_threshold: env_f64("ADAPTIVE_MARGIN_THRESHOLD", 0.025),
            candidate_pool_multiplier: env_usize("CANDIDATE_POOL_MULTIPLIER", 4),
            rate_limit_capacity: env_f64("RATE_LIMIT_CAPACITY", 100.0),
            rate_limit_refill_per_sec: env_f64("RATE_LIMIT_REFILL_PER_SEC", 50.0),
            audit_sample_rate: env_f64("AUDIT_SAMPLE_RATE", 0.25).clamp(0.0, 1.0),
            audit_stream_key: env_str("AUDIT_STREAM_KEY", "rag:audit:stream"),
            audit_dlq_stream_key: env_str("AUDIT_DLQ_STREAM_KEY", "rag:audit:dlq"),
            audit_consumer_group: env_str("AUDIT_CONSUMER_GROUP", "rag-auditors"),
            audit_consumer_name: env_str("AUDIT_CONSUMER_NAME", "worker-1"),
            audit_reclaim_idle_ms: env_u64("AUDIT_RECLAIM_IDLE_MS", 30_000),
            audit_max_retries: env_u64("AUDIT_MAX_RETRIES", 3) as u32,
            embedder_backend: env_str("RAG_EMBEDDER_BACKEND", "mock"),
            reranker_backend: env_str("RAG_RERANKER_BACKEND", "lexical"),
            reranker_model: env_str("RAG_RERANKER_MODEL", "jina-turbo"),
            onnx_embedder_pool_size: env_usize("ONNX_EMBEDDER_POOL_SIZE", 1).max(1),
            onnx_reranker_pool_size: env_usize("ONNX_RERANKER_POOL_SIZE", 1).max(1),
            llm_backend: env_str("RAG_LLM_BACKEND", "mock"),
            llm_base_url: env_str("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            llm_api_key: env_str("LLM_API_KEY", ""),
            llm_model: env_str("LLM_MODEL", "openai/gpt-4o-mini"),
            llm_prompt_cost_per_1m: env_f64("LLM_PROMPT_COST_PER_1M", 0.15),
            llm_completion_cost_per_1m: env_f64("LLM_COMPLETION_COST_PER_1M", 0.60),
            embedding_base_url: env_str("EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
            embedding_api_key: env_str("EMBEDDING_API_KEY", ""),
            embedding_model: env_str("EMBEDDING_MODEL", "text-embedding-3-small"),
        }
    }

    pub fn estimate_llm_cost_usd(&self, prompt_tokens: u32, completion_tokens: u32) -> f64 {
        (f64::from(prompt_tokens) / 1_000_000.0) * self.llm_prompt_cost_per_1m
            + (f64::from(completion_tokens) / 1_000_000.0) * self.llm_completion_cost_per_1m
    }
}

fn env_str(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}

fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(default)
}

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(default)
}

fn env_usize(key: &str, default: usize) -> usize {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_bool(key: &str, default: bool) -> bool {
    env::var(key)
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(default)
}
