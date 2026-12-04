use std::collections::HashSet;

use async_trait::async_trait;
use rag_core::citation::verify_citations;
use rag_core::{RagError, RagResult, RetrievedChunk, TokenUsage};
use serde::{Deserialize, Serialize};

use crate::embedder::tokenize_and_canonicalize;

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub answer: String,
    pub token_usage: TokenUsage,
}

#[derive(Debug, Clone)]
pub struct FaithfulnessEvaluation {
    pub faithfulness_score: f64,
    pub citation_coverage_score: f64,
    pub unsupported_claims: i32,
    pub total_claims: i32,
    pub rationale: String,
    pub auditor_backend: String,
}

#[async_trait]
pub trait LlmGenerator: Send + Sync {
    async fn generate_grounded(
        &self,
        query: &str,
        chunks: &[RetrievedChunk],
    ) -> RagResult<GenerationOutput>;

    async fn generate_grounded_stream(
        &self,
        query: &str,
        chunks: &[RetrievedChunk],
        tx: tokio::sync::mpsc::Sender<String>,
    ) -> RagResult<GenerationOutput> {
        let out = self.generate_grounded(query, chunks).await?;
        let words: Vec<&str> = out.answer.split_inclusive(' ').collect();
        for piece in words.chunks(4) {
            let delta = piece.concat();
            if tx.send(delta).await.is_err() {
                break;
            }
        }
        Ok(out)
    }

    async fn audit_faithfulness(
        &self,
        query: &str,
        answer: &str,
        chunks: &[RetrievedChunk],
    ) -> RagResult<FaithfulnessEvaluation>;

    fn backend_name(&self) -> &'static str;
}

/// Offline grounded generator & deterministic faithfulness auditor.
/// Produces strictly cited answers grounded in retrieved chunks and runs lexical/citation
/// entailment verification without requiring external LLM API credits.
#[derive(Debug, Clone)]
pub struct MockGroundedGenerator {
    prompt_cost_per_1m: f64,
    completion_cost_per_1m: f64,
}

impl MockGroundedGenerator {
    pub fn new(prompt_cost_per_1m: f64, completion_cost_per_1m: f64) -> Self {
        Self {
            prompt_cost_per_1m,
            completion_cost_per_1m,
        }
    }

    fn estimate_cost(&self, prompt_tokens: u32, completion_tokens: u32) -> f64 {
        (f64::from(prompt_tokens) / 1_000_000.0) * self.prompt_cost_per_1m
            + (f64::from(completion_tokens) / 1_000_000.0) * self.completion_cost_per_1m
    }
}

#[async_trait]
impl LlmGenerator for MockGroundedGenerator {
    async fn generate_grounded(
        &self,
        query: &str,
        chunks: &[RetrievedChunk],
    ) -> RagResult<GenerationOutput> {
        let context_tokens: u32 = chunks
            .iter()
            .map(|c| (c.content.split_whitespace().count() as f64 * 1.35) as u32)
            .sum();
        let prompt_tokens = 96 + (query.split_whitespace().count() as u32 * 2) + context_tokens;

        if chunks.is_empty() {
            let answer =
                "Insufficient evidence in the indexed knowledge base to answer this query."
                    .to_string();
            let completion_tokens = 18;
            return Ok(GenerationOutput {
                answer,
                token_usage: TokenUsage {
                    prompt_tokens,
                    completion_tokens,
                    estimated_cost_usd: self.estimate_cost(prompt_tokens, completion_tokens),
                },
            });
        }

        let q_terms: HashSet<String> = tokenize_and_canonicalize(query).into_iter().collect();

        // Pick up to 2 best-matching grounded sentences across the top retrieved chunks.
        let mut candidate_sentences: Vec<(f64, String, String)> = Vec::new();
        for (rank, chunk) in chunks.iter().take(3).enumerate() {
            for raw_sentence in chunk.content.split(['.', '!', '?']) {
                let s = raw_sentence.trim();
                if s.split_whitespace().count() < 5 {
                    continue;
                }
                let s_terms: HashSet<String> = tokenize_and_canonicalize(s).into_iter().collect();
                let overlap = if q_terms.is_empty() {
                    0.0
                } else {
                    q_terms.intersection(&s_terms).count() as f64 / q_terms.len() as f64
                };
                let rank_bonus = 0.25 / (1.0 + rank as f64);
                candidate_sentences.push((
                    overlap + rank_bonus,
                    s.to_string(),
                    chunk.chunk_id.clone(),
                ));
            }
        }

        candidate_sentences
            .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut selected = Vec::new();
        let mut used_chunks = HashSet::new();
        for (_score, sentence, chunk_id) in candidate_sentences {
            if selected.len() >= 2 {
                break;
            }
            if used_chunks.insert(chunk_id.clone()) || selected.is_empty() {
                selected.push(format!("{sentence} [{chunk_id}]."));
            }
        }

        let answer = if selected.is_empty() {
            let top = &chunks[0];
            let snippet: String = top.content.chars().take(220).collect();
            format!("{} [{}].", snippet.trim_end_matches('.'), top.chunk_id)
        } else {
            selected.join(" ")
        };

        let completion_tokens = ((answer.split_whitespace().count() as f64) * 1.35).ceil() as u32;
        Ok(GenerationOutput {
            answer,
            token_usage: TokenUsage {
                prompt_tokens,
                completion_tokens,
                estimated_cost_usd: self.estimate_cost(prompt_tokens, completion_tokens),
            },
        })
    }

    async fn audit_faithfulness(
        &self,
        _query: &str,
        answer: &str,
        chunks: &[RetrievedChunk],
    ) -> RagResult<FaithfulnessEvaluation> {
        let grounding = verify_citations(answer, chunks);

        // Build evidence vocabulary from all retrieved chunks.
        let evidence_vocab: HashSet<String> = chunks
            .iter()
            .flat_map(|c| tokenize_and_canonicalize(&c.content))
            .collect();

        let claims: Vec<&str> = answer
            .split(['.', '!', '?', '\n'])
            .map(str::trim)
            .filter(|s| s.split_whitespace().count() >= 4)
            .collect();

        let total_claims = claims.len() as i32;
        if total_claims == 0 {
            return Ok(FaithfulnessEvaluation {
                faithfulness_score: 0.0,
                citation_coverage_score: grounding.grounding_score,
                unsupported_claims: 0,
                total_claims: 0,
                rationale: "No verifiable factual claims extracted from answer.".to_string(),
                auditor_backend: "deterministic-entailment-v1".to_string(),
            });
        }

        let mut supported_sum = 0.0_f64;
        let mut unsupported_claims = 0_i32;

        for claim in &claims {
            let claim_tokens = tokenize_and_canonicalize(claim);
            if claim_tokens.is_empty() {
                continue;
            }
            let supported_tokens = claim_tokens
                .iter()
                .filter(|t| evidence_vocab.contains(*t))
                .count();
            let support_ratio = supported_tokens as f64 / claim_tokens.len() as f64;
            supported_sum += support_ratio;
            if support_ratio < 0.55 {
                unsupported_claims += 1;
            }
        }

        let lexical_entailment = (supported_sum / f64::from(total_claims)).clamp(0.0, 1.0);
        let invalid_penalty = (grounding.invalid_citations.len() as f64 * 0.2).min(0.6);
        let faithfulness_score = (0.65 * lexical_entailment + 0.35 * grounding.grounding_score
            - invalid_penalty)
            .clamp(0.0, 1.0);

        let rationale = format!(
            "Checked {total_claims} claim(s): lexical_entailment={lexical_entailment:.2}, \
             citation_grounding={:.2}, unsupported_claims={unsupported_claims}, \
             invalid_citations={}.",
            grounding.grounding_score,
            grounding.invalid_citations.len()
        );

        Ok(FaithfulnessEvaluation {
            faithfulness_score,
            citation_coverage_score: grounding.grounding_score,
            unsupported_claims,
            total_claims,
            rationale,
            auditor_backend: "deterministic-entailment-v1".to_string(),
        })
    }

    fn backend_name(&self) -> &'static str {
        "mock-grounded-llm"
    }
}

/// OpenAI / OpenRouter / vLLM compatible Chat Completions client.
pub struct OpenAiCompatGenerator {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    prompt_cost_per_1m: f64,
    completion_cost_per_1m: f64,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
    messages: Vec<ChatMessage<'a>>,
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize)]
struct StreamChunk {
    choices: Vec<StreamChoice>,
    usage: Option<ChatUsage>,
}

#[derive(Deserialize)]
struct StreamChoice {
    delta: StreamDelta,
}

#[derive(Deserialize)]
struct StreamDelta {
    content: Option<String>,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
    usage: Option<ChatUsage>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

#[derive(Deserialize)]
struct ChatUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct JudgeJson {
    faithfulness_score: f64,
    unsupported_claims: i32,
    total_claims: i32,
    rationale: String,
}

impl OpenAiCompatGenerator {
    pub fn new(
        base_url: String,
        api_key: String,
        model: String,
        prompt_cost_per_1m: f64,
        completion_cost_per_1m: f64,
    ) -> RagResult<Self> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(|e| RagError::Llm(format!("failed to build LLM HTTP client: {e}")))?;
        Ok(Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            model,
            prompt_cost_per_1m,
            completion_cost_per_1m,
        })
    }

    async fn chat(&self, system: &str, user: String) -> RagResult<(String, u32, u32)> {
        let url = format!("{}/chat/completions", self.base_url);
        let mut req = self.client.post(&url).json(&ChatRequest {
            model: &self.model,
            temperature: 0.0,
            stream: None,
            stream_options: None,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: system.to_string(),
                },
                ChatMessage {
                    role: "user",
                    content: user,
                },
            ],
        });
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| RagError::Llm(format!("LLM API request failed: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(RagError::Llm(format!("LLM API returned {status}: {body}")));
        }

        let parsed: ChatResponse = resp
            .json()
            .await
            .map_err(|e| RagError::Llm(format!("invalid LLM JSON response: {e}")))?;
        let text = parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .unwrap_or_default();
        let prompt_tokens = parsed
            .usage
            .as_ref()
            .and_then(|u| u.prompt_tokens)
            .unwrap_or(0);
        let completion_tokens = parsed
            .usage
            .as_ref()
            .and_then(|u| u.completion_tokens)
            .unwrap_or(0);
        Ok((text, prompt_tokens, completion_tokens))
    }
}

#[async_trait]
impl LlmGenerator for OpenAiCompatGenerator {
    async fn generate_grounded(
        &self,
        query: &str,
        chunks: &[RetrievedChunk],
    ) -> RagResult<GenerationOutput> {
        let context = chunks
            .iter()
            .map(|c| format!("[{}] ({}): {}", c.chunk_id, c.doc_title, c.content))
            .collect::<Vec<_>>()
            .join("\n\n");

        let system = "You are a strict citation-grounded RAG engine. Answer ONLY using the provided \
                      context chunks. Every factual sentence MUST end with an exact inline citation \
                      using the bracketed chunk ID, e.g. [doc1#c0]. If the context lacks the answer, \
                      say so explicitly without fabricating claims or citations.";
        let user = format!("Question: {query}\n\nContext:\n{context}");
        let (answer, prompt_tokens, completion_tokens) = self.chat(system, user).await?;

        let estimated_cost_usd = (f64::from(prompt_tokens) / 1_000_000.0) * self.prompt_cost_per_1m
            + (f64::from(completion_tokens) / 1_000_000.0) * self.completion_cost_per_1m;

        Ok(GenerationOutput {
            answer,
            token_usage: TokenUsage {
                prompt_tokens,
                completion_tokens,
                estimated_cost_usd,
            },
        })
    }

    async fn generate_grounded_stream(
        &self,
        query: &str,
        chunks: &[RetrievedChunk],
        tx: tokio::sync::mpsc::Sender<String>,
    ) -> RagResult<GenerationOutput> {
        let context = chunks
            .iter()
            .map(|c| format!("[{}] ({}): {}", c.chunk_id, c.doc_title, c.content))
            .collect::<Vec<_>>()
            .join("\n\n");

        let system = "You are a strict citation-grounded RAG engine. Answer ONLY using the provided \
                      context chunks. Every factual sentence MUST end with an exact inline citation \
                      using the bracketed chunk ID, e.g. [doc1#c0]. If the context lacks the answer, \
                      say so explicitly without fabricating claims or citations.";
        let user = format!("Question: {query}\n\nContext:\n{context}");
        let url = format!("{}/chat/completions", self.base_url);

        let mut req = self.client.post(&url).json(&ChatRequest {
            model: &self.model,
            temperature: 0.0,
            stream: Some(true),
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: system.to_string(),
                },
                ChatMessage {
                    role: "user",
                    content: user,
                },
            ],
        });
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }

        let mut resp = req
            .send()
            .await
            .map_err(|e| RagError::Llm(format!("streaming LLM API request failed: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(RagError::Llm(format!("LLM API returned {status}: {body}")));
        }

        let mut full_answer = String::new();
        let mut buffer = String::new();
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u32;

        while let Some(bytes) = resp
            .chunk()
            .await
            .map_err(|e| RagError::Llm(format!("LLM stream read error: {e}")))?
        {
            buffer.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(pos) = buffer.find('\n') {
                let line = buffer[..pos].trim().to_string();
                buffer.drain(..=pos);

                let Some(payload) = line.strip_prefix("data: ") else {
                    continue;
                };
                if payload == "[DONE]" {
                    continue;
                }
                if let Ok(parsed) = serde_json::from_str::<StreamChunk>(payload) {
                    if let Some(usage) = parsed.usage {
                        if let Some(pt) = usage.prompt_tokens {
                            prompt_tokens = pt;
                        }
                        if let Some(ct) = usage.completion_tokens {
                            completion_tokens = ct;
                        }
                    }
                    if let Some(content) = parsed
                        .choices
                        .into_iter()
                        .next()
                        .and_then(|c| c.delta.content)
                    {
                        if !content.is_empty() {
                            full_answer.push_str(&content);
                            if tx.send(content).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            }
        }

        let estimated_cost_usd = (f64::from(prompt_tokens) / 1_000_000.0) * self.prompt_cost_per_1m
            + (f64::from(completion_tokens) / 1_000_000.0) * self.completion_cost_per_1m;

        Ok(GenerationOutput {
            answer: full_answer,
            token_usage: TokenUsage {
                prompt_tokens,
                completion_tokens,
                estimated_cost_usd,
            },
        })
    }

    async fn audit_faithfulness(
        &self,
        query: &str,
        answer: &str,
        chunks: &[RetrievedChunk],
    ) -> RagResult<FaithfulnessEvaluation> {
        let grounding = verify_citations(answer, chunks);
        let context = chunks
            .iter()
            .map(|c| format!("[{}]: {}", c.chunk_id, c.content))
            .collect::<Vec<_>>()
            .join("\n");
        let system = "You are a strict RAG faithfulness auditor. Return ONLY valid JSON with keys: \
                      faithfulness_score (float 0..1), unsupported_claims (int), total_claims (int), \
                      rationale (string).";
        let user = format!("Query: {query}\nAnswer: {answer}\nRetrieved Context:\n{context}");
        let (raw, _, _) = self.chat(system, user).await?;
        let trimmed = raw
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();

        match serde_json::from_str::<JudgeJson>(trimmed) {
            Ok(parsed) => Ok(FaithfulnessEvaluation {
                faithfulness_score: parsed.faithfulness_score.clamp(0.0, 1.0),
                citation_coverage_score: grounding.grounding_score,
                unsupported_claims: parsed.unsupported_claims.max(0),
                total_claims: parsed.total_claims.max(0),
                rationale: parsed.rationale,
                auditor_backend: format!("llm-judge:{}", self.model),
            }),
            Err(_) => {
                // Fallback to deterministic entailment if the LLM didn't emit strict JSON.
                let fallback = MockGroundedGenerator::new(0.0, 0.0);
                fallback.audit_faithfulness(query, answer, chunks).await
            }
        }
    }

    fn backend_name(&self) -> &'static str {
        "openai-compat-llm"
    }
}
