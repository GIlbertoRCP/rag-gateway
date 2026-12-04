use thiserror::Error;

#[derive(Debug, Error)]
pub enum RagError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("rate limit exceeded for client '{0}'")]
    RateLimited(String),

    #[error("database error: {0}")]
    Database(String),

    #[error("cache error: {0}")]
    Cache(String),

    #[error("ml inference error: {0}")]
    Ml(String),

    #[error("llm generation error: {0}")]
    Llm(String),

    #[error("internal error: {0}")]
    Internal(String),
}

pub type RagResult<T> = Result<T, RagError>;
