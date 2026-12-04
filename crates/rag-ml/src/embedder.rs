use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use async_trait::async_trait;
use rag_core::{RagError, RagResult, EMBEDDING_DIM};
use serde::{Deserialize, Serialize};

#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed_query(&self, text: &str) -> RagResult<Vec<f32>>;
    async fn embed_batch(&self, texts: &[String]) -> RagResult<Vec<Vec<f32>>>;
    fn backend_name(&self) -> String;
}

/// Deterministic, zero-dependency semantic-preserving 384-dim embedder.
/// Combines normalized word unigrams, light synonym/concept canonicalization, and
/// character 4-grams via signed feature hashing + L2 normalization.
/// Enables realistic cosine-similarity semantic caching and dense retrieval in CI/offline mode.
#[derive(Debug, Default, Clone)]
pub struct MockSemanticEmbedder;

impl MockSemanticEmbedder {
    pub fn new() -> Self {
        Self
    }

    pub fn embed_sync(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0_f32; EMBEDDING_DIM];
        let tokens = tokenize_and_canonicalize(text);

        for token in &tokens {
            // Word-level feature (dominant weight for semantic paraphrase alignment)
            accumulate_feature(&mut vec, &format!("w:{token}"), 2.4);

            // Subword character 4-grams for morphological similarity
            let padded = format!("<{token}>");
            let chars: Vec<char> = padded.chars().collect();
            if chars.len() >= 4 {
                for win in chars.windows(4) {
                    let gram: String = win.iter().collect();
                    accumulate_feature(&mut vec, &format!("g:{gram}"), 0.55);
                }
            }
        }

        // Word bigrams for phrase semantics
        for pair in tokens.windows(2) {
            accumulate_feature(&mut vec, &format!("b:{}_{}", pair[0], pair[1]), 0.45);
        }

        l2_normalize(&mut vec);
        vec
    }
}

#[async_trait]
impl Embedder for MockSemanticEmbedder {
    async fn embed_query(&self, text: &str) -> RagResult<Vec<f32>> {
        Ok(self.embed_sync(text))
    }

    async fn embed_batch(&self, texts: &[String]) -> RagResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_sync(t)).collect())
    }

    fn backend_name(&self) -> String {
        "mock-hash-384".to_string()
    }
}

/// OpenAI / OpenRouter / vLLM / TEI compatible HTTP embeddings client.
pub struct OpenAiCompatEmbedder {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
}

#[derive(Serialize)]
struct EmbeddingApiRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct EmbeddingApiResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Deserialize)]
struct EmbeddingItem {
    index: usize,
    embedding: Vec<f32>,
}

impl OpenAiCompatEmbedder {
    pub fn new(base_url: String, api_key: String, model: String) -> RagResult<Self> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| RagError::Ml(format!("failed to build HTTP client: {e}")))?;
        Ok(Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            model,
        })
    }
}

#[async_trait]
impl Embedder for OpenAiCompatEmbedder {
    async fn embed_query(&self, text: &str) -> RagResult<Vec<f32>> {
        let mut results = self.embed_batch(&[text.to_string()]).await?;
        results
            .pop()
            .ok_or_else(|| RagError::Ml("empty embedding response".to_string()))
    }

    async fn embed_batch(&self, texts: &[String]) -> RagResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/embeddings", self.base_url);
        let mut req = self.client.post(&url).json(&EmbeddingApiRequest {
            model: &self.model,
            input: texts,
        });
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| RagError::Ml(format!("embedding API request failed: {e}")))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(RagError::Ml(format!(
                "embedding API returned {status}: {body}"
            )));
        }

        let mut parsed: EmbeddingApiResponse = resp
            .json()
            .await
            .map_err(|e| RagError::Ml(format!("invalid embedding API JSON: {e}")))?;
        parsed.data.sort_by_key(|item| item.index);

        Ok(parsed
            .data
            .into_iter()
            .map(|item| fit_to_dim(item.embedding, EMBEDDING_DIM))
            .collect())
    }

    fn backend_name(&self) -> String {
        "openai-compat-embeddings".to_string()
    }
}

#[cfg(feature = "onnx")]
pub struct OnnxFastEmbedder {
    pool: std::sync::Arc<crate::pool::SessionPool<fastembed::TextEmbedding>>,
    label: String,
}

#[cfg(feature = "onnx")]
impl OnnxFastEmbedder {
    pub fn new(pool_size: usize) -> RagResult<Self> {
        let count = pool_size.clamp(1, 16);
        let mut sessions = Vec::with_capacity(count);
        for _ in 0..count {
            let opts = fastembed::InitOptions::new(fastembed::EmbeddingModel::BGESmallENV15)
                .with_show_download_progress(false);
            let model = fastembed::TextEmbedding::try_new(opts)
                .map_err(|e| RagError::Ml(format!("failed to load ONNX BGE-small model: {e}")))?;
            sessions.push(model);
        }
        Ok(Self {
            pool: std::sync::Arc::new(crate::pool::SessionPool::new(sessions)),
            label: format!("onnx-bge-small-en-v1.5(pool={count})"),
        })
    }
}

#[cfg(feature = "onnx")]
#[async_trait]
impl Embedder for OnnxFastEmbedder {
    async fn embed_query(&self, text: &str) -> RagResult<Vec<f32>> {
        let mut out = self.embed_batch(&[text.to_string()]).await?;
        out.pop()
            .ok_or_else(|| RagError::Ml("empty ONNX embedding output".to_string()))
    }

    async fn embed_batch(&self, texts: &[String]) -> RagResult<Vec<Vec<f32>>> {
        let session = self.pool.acquire().await;
        let owned = texts.to_vec();
        tokio::task::spawn_blocking(move || {
            session
                .get()
                .embed(owned, None)
                .map_err(|e| RagError::Ml(format!("ONNX embed inference error: {e}")))
        })
        .await
        .map_err(|e| RagError::Ml(format!("ONNX worker join error: {e}")))?
    }

    fn backend_name(&self) -> String {
        self.label.clone()
    }
}

fn accumulate_feature(vec: &mut [f32], feature: &str, weight: f32) {
    let mut h1 = DefaultHasher::new();
    feature.hash(&mut h1);
    let idx = (h1.finish() as usize) % vec.len();

    let mut h2 = DefaultHasher::new();
    "sign".hash(&mut h2);
    feature.hash(&mut h2);
    let sign = if (h2.finish() & 1) == 0 { 1.0 } else { -1.0 };

    vec[idx] += sign * weight;
}

fn l2_normalize(vec: &mut [f32]) {
    let norm = vec
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for v in vec.iter_mut() {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
}

fn fit_to_dim(mut v: Vec<f32>, dim: usize) -> Vec<f32> {
    if v.len() > dim {
        v.truncate(dim);
    } else if v.len() < dim {
        v.resize(dim, 0.0);
    }
    l2_normalize(&mut v);
    v
}

pub(crate) fn tokenize_and_canonicalize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter_map(|raw| {
            let lower = raw.to_ascii_lowercase();
            if lower.len() < 2 || is_stopword(&lower) {
                return None;
            }
            Some(canonicalize_concept(&lower).to_string())
        })
        .collect()
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "but"
            | "what"
            | "how"
            | "why"
            | "when"
            | "where"
            | "does"
            | "did"
            | "can"
            | "could"
            | "would"
            | "should"
            | "into"
            | "about"
            | "your"
            | "our"
            | "their"
            | "they"
            | "them"
            | "its"
            | "which"
            | "who"
            | "whom"
            | "been"
            | "being"
            | "also"
            | "than"
            | "then"
            | "there"
            | "here"
            | "very"
            | "much"
            | "more"
    )
}

/// Lightweight domain concept normalization so paraphrased queries map closely in mock embedding space.
fn canonicalize_concept(w: &str) -> &str {
    match w {
        "speed" | "fast" | "faster" | "latency" | "delay" | "milliseconds" => "latency",
        "reduce" | "reduces" | "reducing" | "cut" | "cuts" | "lower" | "lowers" | "decrease"
        | "minimize" => "reduce",
        "improve" | "improves" | "boost" | "accelerate" | "accelerates" | "enhance" => "improve",
        "prevent" | "prevents" | "stop" | "avoid" | "eliminate" | "eliminates" => "prevent",
        "caching" | "cached" | "cache" | "memoization" => "cache",
        "vectors" | "vector" | "embeddings" | "embedding" | "dense" => "embedding",
        "keywords" | "keyword" | "lexical" | "bm25" | "tsvector" | "sparse" => "lexical",
        "reranking" | "reranker" | "rerank" | "crossencoder" => "rerank",
        "hallucinations" | "hallucination" | "ungrounded" | "fabricate" | "fabricated" => {
            "hallucination"
        }
        "faithfulness" | "faithful" | "grounded" | "grounding" | "citations" | "citation" => {
            "grounding"
        }
        "fusion" | "combine" | "combines" | "combining" | "merge" | "merges" | "hybrid" | "rrf"
        | "fuse" => "hybrid",
        "quantization" | "quantized" | "fp8" | "int8" | "int4" => "quantization",
        "attention" | "flashattention" | "pagedattention" => "attention",
        "replication" | "replicated" | "replicas" | "consensus" | "raft" => "consensus",
        "inflammation" | "inflammatory" | "cytokine" | "cytokines" => "inflammation",
        "insulin" | "glucose" | "glycemic" | "diabetes" => "metabolic",
        "mutation" | "mutations" | "mutated" | "variant" | "variants" => "mutation",
        "antibodies" | "antibody" | "immunoglobulin" | "immune" => "immune",
        _ => w,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rag_core::cosine_similarity;

    #[test]
    fn test_paraphrase_similarity_beats_unrelated() {
        let emb = MockSemanticEmbedder::new();
        let q1 = emb.embed_sync("How does Redis semantic caching reduce query latency?");
        let q2 = emb.embed_sync("How does Redis semantic cache cut query latency?");
        let q3 = emb.embed_sync("Mitochondrial DNA replication enzymes in yeast cells");

        let sim_close = cosine_similarity(&q1, &q2);
        let sim_far = cosine_similarity(&q1, &q3);
        assert!(
            sim_close > 0.90,
            "expected sim_close > 0.90, got {sim_close}"
        );
        assert!(sim_far < 0.30, "expected sim_far < 0.30, got {sim_far}");
    }
}
