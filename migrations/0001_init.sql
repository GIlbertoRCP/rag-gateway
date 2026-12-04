-- PostgreSQL schema for rag-gateway
-- Requires pgvector extension (pgvector/pgvector:pg16)

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    embedding vector(384) NOT NULL,
    content_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(content, ''))
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- HNSW index for fast approximate cosine similarity search
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index for fast full-text BM25-style keyword retrieval
CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv_gin
    ON chunks USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
    ON chunks (doc_id);

-- Per-request structured telemetry log
CREATE TABLE IF NOT EXISTS query_logs (
    request_id UUID PRIMARY KEY,
    client_id TEXT NOT NULL DEFAULT 'anonymous',
    query_text TEXT NOT NULL,
    retrieval_mode TEXT NOT NULL,
    cache_hit BOOLEAN NOT NULL,
    cache_similarity DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    top_k INTEGER NOT NULL,
    retrieved_chunk_ids TEXT[] NOT NULL DEFAULT '{}',
    cited_chunk_ids TEXT[] NOT NULL DEFAULT '{}',
    grounding_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    embed_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cache_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    retrieve_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rerank_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    generate_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    sampled_for_audit BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created_at
    ON query_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_query_logs_mode
    ON query_logs (retrieval_mode);

-- Async faithfulness audit results produced by rag-worker
CREATE TABLE IF NOT EXISTS audit_results (
    audit_id UUID PRIMARY KEY,
    request_id UUID NOT NULL REFERENCES query_logs(request_id) ON DELETE CASCADE,
    retrieval_mode TEXT NOT NULL,
    faithfulness_score DOUBLE PRECISION NOT NULL,
    citation_coverage_score DOUBLE PRECISION NOT NULL,
    unsupported_claims INTEGER NOT NULL DEFAULT 0,
    total_claims INTEGER NOT NULL DEFAULT 0,
    auditor_backend TEXT NOT NULL,
    rationale TEXT NOT NULL,
    audited_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_results_request_id
    ON audit_results (request_id);

CREATE INDEX IF NOT EXISTS idx_audit_results_audited_at
    ON audit_results (audited_at DESC);
