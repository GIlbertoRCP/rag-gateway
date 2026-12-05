use std::fmt;
use std::str::FromStr;

use rag_proto::v1 as pb;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const EMBEDDING_DIM: usize = 384;
pub const DEFAULT_TENANT_ID: &str = "default";

fn default_tenant_id() -> String {
    DEFAULT_TENANT_ID.to_string()
}

/// Normalizes and validates a `tenant_id` for PostgreSQL and RediSearch TAG safety.
/// Empty strings default to `"default"`. Only ASCII alphanumeric, `_`, and `-` (1..=64 chars) are allowed.
pub fn normalize_tenant_id(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_TENANT_ID.to_string());
    }
    if trimmed.len() > 64 {
        return Err("tenant_id must be at most 64 characters".to_string());
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(
            "tenant_id must contain only ASCII alphanumeric characters, '_' or '-'".to_string(),
        );
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Escapes RediSearch TAG punctuation (such as `-`) for safe `{...}` filter interpolation.
pub fn escape_redis_tag(tag: &str) -> String {
    let mut out = String::with_capacity(tag.len() + 4);
    for c in tag.chars() {
        if c == '-' {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalMode {
    Bm25,
    Dense,
    HybridRrf,
    HybridRerank,
    HybridAdaptive,
}

impl RetrievalMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bm25 => "bm25",
            Self::Dense => "dense",
            Self::HybridRrf => "hybrid_rrf",
            Self::HybridRerank => "hybrid_rerank",
            Self::HybridAdaptive => "hybrid_adaptive",
        }
    }

    /// Alphanumeric tag safe for RediSearch TAG queries without punctuation escaping issues.
    pub fn as_redis_tag(&self) -> &'static str {
        match self {
            Self::Bm25 => "bm25",
            Self::Dense => "dense",
            Self::HybridRrf => "hybridrrf",
            Self::HybridRerank => "hybridrerank",
            Self::HybridAdaptive => "hybridadaptive",
        }
    }

    pub fn all() -> [RetrievalMode; 5] {
        [
            RetrievalMode::Bm25,
            RetrievalMode::Dense,
            RetrievalMode::HybridRrf,
            RetrievalMode::HybridRerank,
            RetrievalMode::HybridAdaptive,
        ]
    }

    pub fn to_proto(&self) -> pb::RetrievalMode {
        match self {
            Self::Bm25 => pb::RetrievalMode::Bm25,
            Self::Dense => pb::RetrievalMode::Dense,
            Self::HybridRrf => pb::RetrievalMode::HybridRrf,
            Self::HybridRerank => pb::RetrievalMode::HybridRerank,
            Self::HybridAdaptive => pb::RetrievalMode::HybridAdaptive,
        }
    }

    pub fn from_proto(value: i32) -> Option<Self> {
        match pb::RetrievalMode::try_from(value).ok()? {
            pb::RetrievalMode::Unspecified => None,
            pb::RetrievalMode::Bm25 => Some(Self::Bm25),
            pb::RetrievalMode::Dense => Some(Self::Dense),
            pb::RetrievalMode::HybridRrf => Some(Self::HybridRrf),
            pb::RetrievalMode::HybridRerank => Some(Self::HybridRerank),
            pb::RetrievalMode::HybridAdaptive => Some(Self::HybridAdaptive),
        }
    }
}

impl fmt::Display for RetrievalMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RetrievalMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bm25" => Ok(Self::Bm25),
            "dense" => Ok(Self::Dense),
            "hybrid_rrf" | "hybrid-rrf" | "rrf" => Ok(Self::HybridRrf),
            "hybrid_rerank" | "hybrid-rerank" | "rerank" => Ok(Self::HybridRerank),
            "hybrid_adaptive" | "hybrid-adaptive" | "adaptive" => Ok(Self::HybridAdaptive),
            other => Err(format!(
                "unknown retrieval mode '{other}'; expected bm25|dense|hybrid_rrf|hybrid_rerank|hybrid_adaptive"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedChunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub doc_title: String,
    pub chunk_index: u32,
    pub content: String,
    pub char_start: u32,
    pub char_end: u32,
    pub score: f64,
    pub bm25_score: f64,
    pub dense_score: f64,
    pub rerank_score: f64,
}

impl RetrievedChunk {
    pub fn to_proto(&self) -> pb::RetrievedChunk {
        pb::RetrievedChunk {
            chunk_id: self.chunk_id.clone(),
            doc_id: self.doc_id.clone(),
            doc_title: self.doc_title.clone(),
            chunk_index: self.chunk_index,
            content: self.content.clone(),
            char_start: self.char_start,
            char_end: self.char_end,
            score: self.score,
            bm25_score: self.bm25_score,
            dense_score: self.dense_score,
            rerank_score: self.rerank_score,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub chunk_id: String,
    pub doc_id: String,
    pub doc_title: String,
    pub char_start: u32,
    pub char_end: u32,
    pub snippet: String,
}

impl Citation {
    pub fn to_proto(&self) -> pb::Citation {
        pb::Citation {
            chunk_id: self.chunk_id.clone(),
            doc_id: self.doc_id.clone(),
            doc_title: self.doc_title.clone(),
            char_start: self.char_start,
            char_end: self.char_end,
            snippet: self.snippet.clone(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageLatenciesMs {
    pub embed_ms: f64,
    pub cache_ms: f64,
    pub retrieve_ms: f64,
    pub rerank_ms: f64,
    pub generate_ms: f64,
    pub total_ms: f64,
    #[serde(default)]
    pub ttft_ms: f64,
}

impl StageLatenciesMs {
    pub fn to_proto(&self) -> pb::StageLatenciesMs {
        pb::StageLatenciesMs {
            embed_ms: self.embed_ms,
            cache_ms: self.cache_ms,
            retrieve_ms: self.retrieve_ms,
            rerank_ms: self.rerank_ms,
            generate_ms: self.generate_ms,
            total_ms: self.total_ms,
            ttft_ms: self.ttft_ms,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub estimated_cost_usd: f64,
}

impl TokenUsage {
    pub fn total_tokens(&self) -> u64 {
        u64::from(self.prompt_tokens) + u64::from(self.completion_tokens)
    }

    pub fn to_proto(&self) -> pb::TokenUsage {
        pb::TokenUsage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            estimated_cost_usd: self.estimated_cost_usd,
        }
    }
}

/// Cached payload stored in Redis for semantic cache hits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedAnswer {
    pub answer: String,
    pub retrieved_chunks: Vec<RetrievedChunk>,
    pub citations: Vec<Citation>,
    pub citation_grounding_score: f64,
    pub invalid_citations: Vec<String>,
    pub original_prompt_tokens: u32,
    pub original_completion_tokens: u32,
    pub original_cost_usd: f64,
    #[serde(default)]
    pub reranker_triggered: bool,
}

/// Event pushed onto Redis Streams (`rag:audit:stream`) for async faithfulness auditing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEvent {
    pub request_id: Uuid,
    #[serde(default = "default_tenant_id")]
    pub tenant_id: String,
    #[serde(default)]
    pub trace_id: String,
    pub query: String,
    pub retrieval_mode: RetrievalMode,
    pub answer: String,
    pub retrieved_chunks: Vec<RetrievedChunk>,
    pub cited_chunk_ids: Vec<String>,
}

/// Persisted result written by `rag-worker` back to Postgres `audit_results`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditResultRecord {
    pub audit_id: Uuid,
    pub request_id: Uuid,
    #[serde(default = "default_tenant_id")]
    pub tenant_id: String,
    pub retrieval_mode: RetrievalMode,
    pub faithfulness_score: f64,
    pub citation_coverage_score: f64,
    pub unsupported_claims: i32,
    pub total_claims: i32,
    pub auditor_backend: String,
    pub rationale: String,
}

/// Compute cosine similarity between two equal-length vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xf = f64::from(*x);
        let yf = f64::from(*y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Weighted Reciprocal Rank Fusion score helper (1-indexed ranks).
pub fn weighted_rrf_score(
    bm25_rank: Option<usize>,
    dense_rank: Option<usize>,
    k: f64,
    bm25_weight: f64,
    dense_weight: f64,
) -> f64 {
    let b = bm25_rank
        .map(|r| bm25_weight / (k + r as f64))
        .unwrap_or(0.0);
    let d = dense_rank
        .map(|r| dense_weight / (k + r as f64))
        .unwrap_or(0.0);
    b + d
}

/// Confidence-gated adaptive reranking decision.
/// Skips the expensive cross-encoder when retrieval already has high dense confidence
/// and a clear margin over the runner-up candidate.
pub fn should_trigger_adaptive_rerank(
    candidates: &[RetrievedChunk],
    dense_confidence_threshold: f64,
    margin_threshold: f64,
) -> bool {
    if candidates.len() <= 1 {
        return false;
    }
    // Evaluate top-2 unique documents by their dense cosine similarity so multiple chunks
    // from the same document don't artificially collapse the inter-document margin.
    let mut best_dense = f64::NEG_INFINITY;
    let mut best_doc: Option<&str> = None;
    for c in candidates {
        if c.dense_score > best_dense {
            best_dense = c.dense_score;
            best_doc = Some(c.doc_id.as_str());
        }
    }
    let mut second_dense = 0.0_f64;
    for c in candidates {
        if Some(c.doc_id.as_str()) != best_doc && c.dense_score > second_dense {
            second_dense = c.dense_score;
        }
    }

    let top1_is_top_dense = best_doc == Some(candidates[0].doc_id.as_str());
    let margin = (best_dense - second_dense).max(0.0);

    // High confidence: top-1 RRF agrees with top-1 dense, dense score is strong, and margin is clear.
    let high_confidence =
        top1_is_top_dense && best_dense >= dense_confidence_threshold && margin >= margin_threshold;
    !high_confidence
}

/// Computes query-length-aware RRF weights `(bm25_weight, dense_weight)`.
/// Short/medium queries (`<= 30` alphanumeric words) preserve the configured weights unchanged.
/// Long paragraph queries (`> 30` words, e.g. BEIR ArguAna) linearly decay `bm25_weight` to `0.0`
/// by 60 words so noisy lexical overlap does not pollute dense semantic retrieval.
pub fn compute_dynamic_rrf_weights(
    query: &str,
    base_bm25_weight: f64,
    base_dense_weight: f64,
) -> (f64, f64) {
    let word_count = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .count();
    if word_count <= 30 {
        return (base_bm25_weight, base_dense_weight);
    }
    if word_count >= 60 {
        return (0.0, (base_bm25_weight + base_dense_weight).max(1.0));
    }
    let ratio = (60 - word_count) as f64 / 30.0;
    let bm25_w = base_bm25_weight * ratio;
    let total = base_bm25_weight + base_dense_weight;
    (bm25_w, (total - bm25_w).max(base_dense_weight))
}

/// Reciprocal Rank Fusion score helper (1-indexed ranks, equal weight 1.0/1.0).
pub fn rrf_score(bm25_rank: Option<usize>, dense_rank: Option<usize>, k: f64) -> f64 {
    weighted_rrf_score(bm25_rank, dense_rank, k, 1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rrf_score_fusion() {
        let both = rrf_score(Some(1), Some(1), 60.0);
        let single = rrf_score(Some(1), None, 60.0);
        assert!((both - 2.0 / 61.0).abs() < 1e-12);
        assert!((single - 1.0 / 61.0).abs() < 1e-12);
        assert!(both > single);
    }

    #[test]
    fn test_normalize_tenant_id_and_redis_tag_escape() {
        assert_eq!(normalize_tenant_id("").unwrap(), "default");
        assert_eq!(
            normalize_tenant_id("  Acme-Corp_1 ").unwrap(),
            "acme-corp_1"
        );
        assert_eq!(escape_redis_tag("acme-corp_1"), "acme\\-corp_1");
        assert!(normalize_tenant_id("acme} | @mode:{bm25").is_err());
        assert!(normalize_tenant_id(&"a".repeat(65)).is_err());
    }

    #[test]
    fn test_dynamic_rrf_weights_preserve_short_and_decay_paragraph_queries() {
        let short = "Does vitamin D deficiency increase multiple sclerosis risk?";
        assert_eq!(compute_dynamic_rrf_weights(short, 0.25, 0.75), (0.25, 0.75));

        let mid = (0..45)
            .map(|i| format!("term{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let (mid_b, mid_d) = compute_dynamic_rrf_weights(&mid, 0.25, 0.75);
        assert!(mid_b > 0.10 && mid_b < 0.15, "mid_b={mid_b}");
        assert!((mid_b + mid_d - 1.0).abs() < 1e-9);

        let long = (0..80)
            .map(|i| format!("term{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let (long_b, long_d) = compute_dynamic_rrf_weights(&long, 0.25, 0.75);
        assert_eq!(long_b, 0.0);
        assert_eq!(long_d, 1.0);
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0_f32, 0.0, 0.0];
        let b = vec![1.0_f32, 0.0, 0.0];
        let c = vec![0.0_f32, 1.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-9);
        assert!(cosine_similarity(&a, &c).abs() < 1e-9);
    }

    #[test]
    fn test_weighted_rrf_prioritizes_dense_over_weak_bm25() {
        let dense_top = weighted_rrf_score(None, Some(1), 60.0, 0.25, 0.75);
        let bm25_top = weighted_rrf_score(Some(1), None, 60.0, 0.25, 0.75);
        assert!(dense_top > bm25_top * 2.5);
    }

    #[test]
    fn test_adaptive_rerank_skips_high_confidence_and_triggers_ambiguous() {
        let mk = |doc: &str, dense: f64| RetrievedChunk {
            chunk_id: format!("{doc}#c0"),
            doc_id: doc.to_string(),
            doc_title: doc.to_string(),
            chunk_index: 0,
            content: "sample".to_string(),
            char_start: 0,
            char_end: 6,
            score: dense,
            bm25_score: 0.1,
            dense_score: dense,
            rerank_score: 0.0,
        };

        // High confidence: top1 dense=0.86, runner-up=0.78 (margin=0.08 >= 0.03) -> skip rerank
        let confident = vec![mk("d1", 0.86), mk("d1", 0.84), mk("d2", 0.78)];
        assert!(!should_trigger_adaptive_rerank(&confident, 0.78, 0.03));

        // Ambiguous: close margin (0.81 vs 0.80) -> trigger rerank
        let ambiguous = vec![mk("d1", 0.81), mk("d2", 0.80)];
        assert!(should_trigger_adaptive_rerank(&ambiguous, 0.78, 0.03));

        // Disagreement: top1 RRF is not top dense -> trigger rerank
        let disagreement = vec![mk("d1", 0.72), mk("d2", 0.85)];
        assert!(should_trigger_adaptive_rerank(&disagreement, 0.78, 0.03));
    }
}
