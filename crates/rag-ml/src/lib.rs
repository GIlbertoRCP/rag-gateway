pub mod embedder;
pub mod llm;
pub mod pool;
pub mod reranker;

use std::sync::Arc;

use rag_core::{GatewayConfig, RagResult};

pub use embedder::{Embedder, MockSemanticEmbedder, OpenAiCompatEmbedder};
pub use llm::{
    FaithfulnessEvaluation, GenerationOutput, LlmGenerator, MockGroundedGenerator,
    OpenAiCompatGenerator,
};
pub use reranker::{LexicalCrossEncoderReranker, Reranker};

#[cfg(feature = "onnx")]
pub use embedder::OnnxFastEmbedder;
#[cfg(feature = "onnx")]
pub use reranker::OnnxCrossEncoderReranker;

pub fn build_embedder(cfg: &GatewayConfig) -> RagResult<Arc<dyn Embedder>> {
    match cfg.embedder_backend.trim().to_ascii_lowercase().as_str() {
        "mock" | "local" => Ok(Arc::new(MockSemanticEmbedder::new())),
        "openai" | "openrouter" | "vllm" => Ok(Arc::new(OpenAiCompatEmbedder::new(
            cfg.embedding_base_url.clone(),
            cfg.embedding_api_key.clone(),
            cfg.embedding_model.clone(),
        )?)),
        #[cfg(feature = "onnx")]
        "onnx" | "fastembed" => Ok(Arc::new(OnnxFastEmbedder::new(
            cfg.onnx_embedder_pool_size,
        )?)),
        #[cfg(not(feature = "onnx"))]
        "onnx" | "fastembed" => Err(rag_core::RagError::Config(
            "RAG_EMBEDDER_BACKEND=onnx requires compiling with `--features onnx`".to_string(),
        )),
        other => Err(rag_core::RagError::Config(format!(
            "unsupported RAG_EMBEDDER_BACKEND '{other}' (expected mock|openai|onnx)"
        ))),
    }
}

pub fn build_reranker(cfg: &GatewayConfig) -> RagResult<Arc<dyn Reranker>> {
    match cfg.reranker_backend.trim().to_ascii_lowercase().as_str() {
        "lexical" | "mock" | "local" => Ok(Arc::new(LexicalCrossEncoderReranker::new())),
        #[cfg(feature = "onnx")]
        "onnx" | "fastembed" => Ok(Arc::new(OnnxCrossEncoderReranker::new(
            &cfg.reranker_model,
            cfg.onnx_reranker_pool_size,
        )?)),
        #[cfg(not(feature = "onnx"))]
        "onnx" | "fastembed" => Err(rag_core::RagError::Config(
            "RAG_RERANKER_BACKEND=onnx requires compiling with `--features onnx`".to_string(),
        )),
        other => Err(rag_core::RagError::Config(format!(
            "unsupported RAG_RERANKER_BACKEND '{other}' (expected lexical|onnx)"
        ))),
    }
}

pub fn build_llm(cfg: &GatewayConfig) -> RagResult<Arc<dyn LlmGenerator>> {
    match cfg.llm_backend.trim().to_ascii_lowercase().as_str() {
        "mock" | "offline" => Ok(Arc::new(MockGroundedGenerator::new(
            cfg.llm_prompt_cost_per_1m,
            cfg.llm_completion_cost_per_1m,
        ))),
        "openai" | "openrouter" | "vllm" => Ok(Arc::new(OpenAiCompatGenerator::new(
            cfg.llm_base_url.clone(),
            cfg.llm_api_key.clone(),
            cfg.llm_model.clone(),
            cfg.llm_prompt_cost_per_1m,
            cfg.llm_completion_cost_per_1m,
        )?)),
        other => Err(rag_core::RagError::Config(format!(
            "unsupported RAG_LLM_BACKEND '{other}' (expected mock|openai|openrouter|vllm)"
        ))),
    }
}
