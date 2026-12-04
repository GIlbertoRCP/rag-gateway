use std::fmt;
use std::str::FromStr;

use rag_proto::v1 as pb;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const EMBEDDING_DIM: usize = 384;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalMode {
    Bm25,
    Dense,
    HybridRrf,
    HybridRerank,
}

impl RetrievalMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bm25 => "bm25",
            Self::Dense => "dense",
            Self::HybridRrf => "hybrid_rrf",
            Self::HybridRerank => "hybrid_rerank",
        }
    }

    /// Alphanumeric tag safe for RediSearch TAG queries without punctuation escaping issues.
    pub fn as_redis_tag(&self) -> &'static str {
        match self {
            Self::Bm25 => "bm25",
            Self::Dense => "dense",
            Self::HybridRrf => "hybridrrf",
            Self::HybridRerank => "hybridrerank",
        }
    }

    pub fn all() -> [RetrievalMode; 4] {
        [
            RetrievalMode::Bm25,
            RetrievalMode::Dense,
            RetrievalMode::HybridRrf,
            RetrievalMode::HybridRerank,
        ]
    }

    pub fn to_proto(&self) -> pb::RetrievalMode {
        match self {
            Self::Bm25 => pb::RetrievalMode::Bm25,
            Self::Dense => pb::RetrievalMode::Dense,
            Self::HybridRrf => pb::RetrievalMode::HybridRrf,
            Self::HybridRerank => pb::RetrievalMode::HybridRerank,
        }
    }

    pub fn from_proto(value: i32) -> Option<Self> {
        match pb::RetrievalMode::try_from(value).ok()? {
            pb::RetrievalMode::Unspecified => None,
            pb::RetrievalMode::Bm25 => Some(Self::Bm25),
            pb::RetrievalMode::Dense => Some(Self::Dense),
            pb::RetrievalMode::HybridRrf => Some(Self::HybridRrf),
            pb::RetrievalMode::HybridRerank => Some(Self::HybridRerank),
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
            other => Err(format!(
                "unknown retrieval mode '{other}'; expected bm25|dense|hybrid_rrf|hybrid_rerank"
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
}

/// Event pushed onto Redis Streams (`rag:audit:stream`) for async faithfulness auditing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEvent {
    pub request_id: Uuid,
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

/// Reciprocal Rank Fusion score helper (1-indexed ranks).
pub fn rrf_score(bm25_rank: Option<usize>, dense_rank: Option<usize>, k: f64) -> f64 {
    let b = bm25_rank.map(|r| 1.0 / (k + r as f64)).unwrap_or(0.0);
    let d = dense_rank.map(|r| 1.0 / (k + r as f64)).unwrap_or(0.0);
    b + d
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
    fn test_cosine_similarity() {
        let a = vec![1.0_f32, 0.0, 0.0];
        let b = vec![1.0_f32, 0.0, 0.0];
        let c = vec![0.0_f32, 1.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-9);
        assert!(cosine_similarity(&a, &c).abs() < 1e-9);
    }
}
