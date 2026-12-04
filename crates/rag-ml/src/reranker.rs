use std::collections::HashSet;

use async_trait::async_trait;
use rag_core::{RagResult, RetrievedChunk};

use crate::embedder::tokenize_and_canonicalize;

#[async_trait]
pub trait Reranker: Send + Sync {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<RetrievedChunk>,
        top_k: usize,
    ) -> RagResult<Vec<RetrievedChunk>>;

    fn backend_name(&self) -> String;
}

/// Deterministic cross-encoder-style fine-grained interaction reranker.
/// Scores query-chunk pairs using exact phrase matches, bigram overlap, title alignment,
/// term proximity density, and base retrieval score.
#[derive(Debug, Default, Clone)]
pub struct LexicalCrossEncoderReranker;

impl LexicalCrossEncoderReranker {
    pub fn new() -> Self {
        Self
    }

    fn pair_score(query: &str, chunk: &RetrievedChunk) -> f64 {
        let q_tokens = tokenize_and_canonicalize(query);
        if q_tokens.is_empty() {
            return chunk.score;
        }
        let q_set: HashSet<&str> = q_tokens.iter().map(String::as_str).collect();
        let c_tokens = tokenize_and_canonicalize(&chunk.content);
        let t_tokens = tokenize_and_canonicalize(&chunk.doc_title);

        if c_tokens.is_empty() {
            return 0.0;
        }

        // 1. Term coverage ratio
        let c_set: HashSet<&str> = c_tokens.iter().map(String::as_str).collect();
        let overlap = q_set.intersection(&c_set).count() as f64 / q_set.len() as f64;

        // 2. Title match signal
        let t_set: HashSet<&str> = t_tokens.iter().map(String::as_str).collect();
        let title_overlap = q_set.intersection(&t_set).count() as f64 / q_set.len() as f64;

        // 3. Bigram exact-order signal
        let q_bigrams: HashSet<(&str, &str)> = q_tokens
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        let c_bigrams: HashSet<(&str, &str)> = c_tokens
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        let bigram_score = if q_bigrams.is_empty() {
            0.0
        } else {
            q_bigrams.intersection(&c_bigrams).count() as f64 / q_bigrams.len() as f64
        };

        // 4. Proximity score: tightest window containing matched query terms
        let positions: Vec<usize> = c_tokens
            .iter()
            .enumerate()
            .filter_map(|(i, t)| q_set.contains(t.as_str()).then_some(i))
            .collect();
        let proximity = if positions.len() >= 2 {
            let span = (positions[positions.len() - 1] - positions[0] + 1) as f64;
            (positions.len() as f64 / span).clamp(0.0, 1.0)
        } else if positions.len() == 1 {
            0.35
        } else {
            0.0
        };

        // 5. Exact raw query substring boost
        let q_lower = query.to_ascii_lowercase();
        let exact_phrase_boost = if chunk.content.to_ascii_lowercase().contains(&q_lower) {
            0.25
        } else {
            0.0
        };

        (0.42 * overlap
            + 0.22 * bigram_score
            + 0.16 * title_overlap
            + 0.12 * proximity
            + 0.08 * chunk.score.clamp(0.0, 1.0)
            + exact_phrase_boost)
            .clamp(0.0, 1.5)
    }
}

#[async_trait]
impl Reranker for LexicalCrossEncoderReranker {
    async fn rerank(
        &self,
        query: &str,
        mut candidates: Vec<RetrievedChunk>,
        top_k: usize,
    ) -> RagResult<Vec<RetrievedChunk>> {
        for c in &mut candidates {
            let rs = Self::pair_score(query, c);
            c.rerank_score = rs;
            c.score = rs;
        }
        candidates.sort_by(|a, b| {
            b.rerank_score
                .partial_cmp(&a.rerank_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(top_k);
        Ok(candidates)
    }

    fn backend_name(&self) -> String {
        "lexical-cross-encoder".to_string()
    }
}

#[cfg(feature = "onnx")]
pub struct OnnxCrossEncoderReranker {
    pool: std::sync::Arc<crate::pool::SessionPool<fastembed::TextRerank>>,
    label: String,
}

#[cfg(feature = "onnx")]
impl OnnxCrossEncoderReranker {
    pub fn new(model_name: &str, pool_size: usize) -> RagResult<Self> {
        let (rerank_model, base_label) = match model_name.trim().to_ascii_lowercase().as_str() {
            "bge-base" | "bge" | "bge-reranker-base" => (
                fastembed::RerankerModel::BGERerankerBase,
                "onnx-bge-reranker-base",
            ),
            _ => (
                fastembed::RerankerModel::JINARerankerV1TurboEn,
                "onnx-jina-reranker-v1-turbo-en",
            ),
        };
        let count = pool_size.clamp(1, 16);
        let mut sessions = Vec::with_capacity(count);
        for _ in 0..count {
            let opts = fastembed::RerankInitOptions::new(rerank_model.clone())
                .with_show_download_progress(false);
            let model = fastembed::TextRerank::try_new(opts).map_err(|e| {
                rag_core::RagError::Ml(format!("failed to load ONNX cross-encoder reranker: {e}"))
            })?;
            sessions.push(model);
        }
        Ok(Self {
            pool: std::sync::Arc::new(crate::pool::SessionPool::new(sessions)),
            label: format!("{base_label}(pool={count})"),
        })
    }
}

#[cfg(feature = "onnx")]
#[async_trait]
impl Reranker for OnnxCrossEncoderReranker {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<RetrievedChunk>,
        top_k: usize,
    ) -> RagResult<Vec<RetrievedChunk>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let session = self.pool.acquire().await;
        let query_owned = query.to_string();
        let docs: Vec<String> = candidates.iter().map(|c| c.content.clone()).collect();

        let scored = tokio::task::spawn_blocking(move || {
            session
                .get()
                .rerank(query_owned, docs, false, None)
                .map_err(|e| rag_core::RagError::Ml(format!("ONNX rerank inference error: {e}")))
        })
        .await
        .map_err(|e| rag_core::RagError::Ml(format!("ONNX reranker join error: {e}")))??;

        let mut reranked = Vec::with_capacity(top_k.min(candidates.len()));
        for item in scored.into_iter().take(top_k) {
            if let Some(orig) = candidates.get(item.index) {
                let mut updated = orig.clone();
                updated.rerank_score = f64::from(item.score);
                updated.score = f64::from(item.score);
                reranked.push(updated);
            }
        }
        Ok(reranked)
    }

    fn backend_name(&self) -> String {
        self.label.clone()
    }
}
