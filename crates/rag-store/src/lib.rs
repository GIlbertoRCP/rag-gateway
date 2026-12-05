use rag_core::chunker::TextChunk;
use rag_core::{
    AuditResultRecord, RagError, RagResult, RetrievalMode, RetrievedChunk, StageLatenciesMs,
    TokenUsage,
};
use serde_json::Value as JsonValue;
use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, Row};
use uuid::Uuid;

const INIT_MIGRATION_SQL: &str = include_str!("../../../migrations/0001_init.sql");
const MULTI_TENANCY_MIGRATION_SQL: &str =
    include_str!("../../../migrations/0002_multi_tenancy.sql");
const METADATA_GIN_MIGRATION_SQL: &str = include_str!("../../../migrations/0003_metadata_gin.sql");

#[derive(Debug, Clone)]
pub struct ModeAuditSummary {
    pub retrieval_mode: String,
    pub audited_count: u64,
    pub avg_faithfulness: f64,
    pub avg_citation_coverage: f64,
    pub total_unsupported_claims: u64,
    pub total_claims: u64,
}

#[derive(Debug, Clone)]
pub struct TenantAuditSummary {
    pub tenant_id: String,
    pub total_audited: u64,
    pub overall_avg_faithfulness: f64,
    pub overall_avg_citation_coverage: f64,
    pub by_mode: Vec<ModeAuditSummary>,
}

#[derive(Debug, Clone)]
pub struct DocumentListItem {
    pub doc_id: String,
    pub title: String,
    pub chunk_count: u64,
    pub metadata: JsonValue,
    pub updated_at: String,
}

#[derive(Debug, Clone)]
pub struct DocumentListPage {
    pub total_documents: u64,
    pub documents: Vec<DocumentListItem>,
}

#[derive(Clone)]
pub struct PgStore {
    pool: PgPool,
}

#[derive(Debug, Clone, Copy)]
pub struct HybridRrfParams {
    pub candidate_pool: usize,
    pub top_k: usize,
    pub rrf_k: f64,
    pub bm25_weight: f64,
    pub dense_weight: f64,
}

#[derive(Debug, Clone)]
pub struct QueryLogInsert {
    pub request_id: Uuid,
    pub tenant_id: String,
    pub client_id: String,
    pub query_text: String,
    pub retrieval_mode: RetrievalMode,
    pub cache_hit: bool,
    pub cache_similarity: f64,
    pub top_k: i32,
    pub retrieved_chunk_ids: Vec<String>,
    pub cited_chunk_ids: Vec<String>,
    pub grounding_score: f64,
    pub latencies: StageLatenciesMs,
    pub token_usage: TokenUsage,
    pub sampled_for_audit: bool,
}

impl PgStore {
    pub async fn connect(database_url: &str, max_connections: u32) -> RagResult<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(max_connections)
            .after_connect(|conn, _meta| {
                Box::pin(async move {
                    // Enable pgvector 0.8+ iterative HNSW scan when available so filtered
                    // multi-tenant KNN queries never under-return for small tenants.
                    let _ = sqlx::query("SET hnsw.iterative_scan = relaxed_order")
                        .execute(conn)
                        .await;
                    Ok(())
                })
            })
            .connect(database_url)
            .await
            .map_err(|e| RagError::Database(format!("failed to connect to PostgreSQL: {e}")))?;
        Ok(Self { pool })
    }

    pub async fn run_migrations(&self) -> RagResult<()> {
        sqlx::raw_sql(INIT_MIGRATION_SQL)
            .execute(&self.pool)
            .await
            .map_err(|e| RagError::Database(format!("failed to run init schema migration: {e}")))?;
        sqlx::raw_sql(MULTI_TENANCY_MIGRATION_SQL)
            .execute(&self.pool)
            .await
            .map_err(|e| {
                RagError::Database(format!("failed to run multi-tenancy migration: {e}"))
            })?;
        sqlx::raw_sql(METADATA_GIN_MIGRATION_SQL)
            .execute(&self.pool)
            .await
            .map_err(|e| {
                RagError::Database(format!("failed to run metadata GIN migration: {e}"))
            })?;
        Ok(())
    }

    pub async fn ping(&self) -> bool {
        sqlx::query("SELECT 1").execute(&self.pool).await.is_ok()
    }

    /// Upsert a document and replace its chunks atomically in a single transaction, scoped to `tenant_id`.
    pub async fn upsert_document_with_chunks(
        &self,
        tenant_id: &str,
        doc_id: &str,
        title: &str,
        metadata: &JsonValue,
        chunks: &[TextChunk],
        embeddings: &[Vec<f32>],
    ) -> RagResult<usize> {
        if chunks.len() != embeddings.len() {
            return Err(RagError::InvalidArgument(
                "chunks and embeddings length mismatch".to_string(),
            ));
        }

        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| RagError::Database(format!("begin tx failed: {e}")))?;

        sqlx::query(
            "INSERT INTO documents (tenant_id, doc_id, title, metadata, updated_at)
             VALUES ($1, $2, $3, $4, NOW())
             ON CONFLICT (tenant_id, doc_id) DO UPDATE
             SET title = EXCLUDED.title,
                 metadata = EXCLUDED.metadata,
                 updated_at = NOW()",
        )
        .bind(tenant_id)
        .bind(doc_id)
        .bind(title)
        .bind(metadata)
        .execute(&mut *tx)
        .await
        .map_err(|e| RagError::Database(format!("upsert document failed: {e}")))?;

        sqlx::query("DELETE FROM chunks WHERE tenant_id = $1 AND doc_id = $2")
            .bind(tenant_id)
            .bind(doc_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| RagError::Database(format!("clear existing chunks failed: {e}")))?;

        for (chunk, emb) in chunks.iter().zip(embeddings.iter()) {
            let vec_literal = vector_to_pg_literal(emb);
            sqlx::query(
                "INSERT INTO chunks (tenant_id, id, doc_id, chunk_index, content, char_start, char_end, embedding)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector)",
            )
            .bind(tenant_id)
            .bind(&chunk.chunk_id)
            .bind(&chunk.doc_id)
            .bind(chunk.chunk_index as i32)
            .bind(&chunk.content)
            .bind(chunk.char_start as i32)
            .bind(chunk.char_end as i32)
            .bind(vec_literal)
            .execute(&mut *tx)
            .await
            .map_err(|e| RagError::Database(format!("insert chunk '{}' failed: {e}", chunk.chunk_id)))?;
        }

        tx.commit()
            .await
            .map_err(|e| RagError::Database(format!("commit tx failed: {e}")))?;

        Ok(chunks.len())
    }

    /// BM25-style PostgreSQL full-text search using GIN-indexed tsvector and length-normalized ts_rank_cd.
    pub async fn search_bm25(
        &self,
        tenant_id: &str,
        query: &str,
        top_k: usize,
        metadata_filter: Option<&JsonValue>,
    ) -> RagResult<Vec<RetrievedChunk>> {
        let tsquery = build_or_tsquery(query);
        if tsquery.is_empty() {
            return Ok(Vec::new());
        }

        let rows = sqlx::query(
            "SELECT
                c.id,
                c.doc_id,
                d.title AS doc_title,
                c.chunk_index,
                c.content,
                c.char_start,
                c.char_end,
                ts_rank_cd(c.content_tsv, to_tsquery('english', $2), 32)::double precision AS bm25_score
             FROM chunks c
             JOIN documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
             WHERE c.tenant_id = $1
               AND c.content_tsv @@ to_tsquery('english', $2)
               AND ($4::jsonb IS NULL OR d.metadata @> $4::jsonb)
             ORDER BY bm25_score DESC, c.id ASC
             LIMIT $3",
        )
        .bind(tenant_id)
        .bind(&tsquery)
        .bind(top_k as i64)
        .bind(metadata_filter)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| RagError::Database(format!("bm25 search failed: {e}")))?;

        Ok(rows
            .into_iter()
            .map(|r| {
                let bm25: f64 = r.get("bm25_score");
                RetrievedChunk {
                    chunk_id: r.get("id"),
                    doc_id: r.get("doc_id"),
                    doc_title: r.get("doc_title"),
                    chunk_index: r.get::<i32, _>("chunk_index") as u32,
                    content: r.get("content"),
                    char_start: r.get::<i32, _>("char_start") as u32,
                    char_end: r.get::<i32, _>("char_end") as u32,
                    score: bm25,
                    bm25_score: bm25,
                    dense_score: 0.0,
                    rerank_score: 0.0,
                }
            })
            .collect())
    }

    /// Dense HNSW cosine-similarity search via pgvector `<=>` operator, strictly scoped to `tenant_id`.
    pub async fn search_dense(
        &self,
        tenant_id: &str,
        embedding: &[f32],
        top_k: usize,
        metadata_filter: Option<&JsonValue>,
    ) -> RagResult<Vec<RetrievedChunk>> {
        let vec_literal = vector_to_pg_literal(embedding);

        let rows = sqlx::query(
            "SELECT
                c.id,
                c.doc_id,
                d.title AS doc_title,
                c.chunk_index,
                c.content,
                c.char_start,
                c.char_end,
                (1.0 - (c.embedding <=> $2::vector))::double precision AS dense_score
             FROM chunks c
             JOIN documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
             WHERE c.tenant_id = $1
               AND ($4::jsonb IS NULL OR d.metadata @> $4::jsonb)
             ORDER BY c.embedding <=> $2::vector ASC, c.id ASC
             LIMIT $3",
        )
        .bind(tenant_id)
        .bind(&vec_literal)
        .bind(top_k as i64)
        .bind(metadata_filter)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| RagError::Database(format!("dense search failed: {e}")))?;

        Ok(rows
            .into_iter()
            .map(|r| {
                let dense: f64 = r.get("dense_score");
                RetrievedChunk {
                    chunk_id: r.get("id"),
                    doc_id: r.get("doc_id"),
                    doc_title: r.get("doc_title"),
                    chunk_index: r.get::<i32, _>("chunk_index") as u32,
                    content: r.get("content"),
                    char_start: r.get::<i32, _>("char_start") as u32,
                    char_end: r.get::<i32, _>("char_end") as u32,
                    score: dense,
                    bm25_score: 0.0,
                    dense_score: dense,
                    rerank_score: 0.0,
                }
            })
            .collect())
    }

    /// Single-query weighted SQL Reciprocal Rank Fusion (RRF) combining BM25 FTS and pgvector HNSW dense search.
    pub async fn search_hybrid_rrf(
        &self,
        tenant_id: &str,
        query: &str,
        embedding: &[f32],
        params: HybridRrfParams,
        metadata_filter: Option<&JsonValue>,
    ) -> RagResult<Vec<RetrievedChunk>> {
        let tsquery = build_or_tsquery(query);
        if tsquery.is_empty() {
            return self
                .search_dense(tenant_id, embedding, params.top_k, metadata_filter)
                .await;
        }
        let vec_literal = vector_to_pg_literal(embedding);
        let pool_limit = params.candidate_pool.max(params.top_k) as i64;

        let rows = sqlx::query(
            "WITH bm25_ranked AS (
                SELECT
                    c.id,
                    ROW_NUMBER() OVER (
                        ORDER BY ts_rank_cd(c.content_tsv, to_tsquery('english', $2), 32) DESC, c.id ASC
                    ) AS r_bm25,
                    ts_rank_cd(c.content_tsv, to_tsquery('english', $2), 32)::double precision AS bm25_score
                FROM chunks c
                JOIN documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
                WHERE c.tenant_id = $1
                  AND c.content_tsv @@ to_tsquery('english', $2)
                  AND ($9::jsonb IS NULL OR d.metadata @> $9::jsonb)
                ORDER BY bm25_score DESC, c.id ASC
                LIMIT $4
            ),
            dense_ranked AS (
                SELECT
                    c.id,
                    ROW_NUMBER() OVER (
                        ORDER BY c.embedding <=> $3::vector ASC, c.id ASC
                    ) AS r_dense,
                    (1.0 - (c.embedding <=> $3::vector))::double precision AS dense_score
                FROM chunks c
                JOIN documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
                WHERE c.tenant_id = $1
                  AND ($9::jsonb IS NULL OR d.metadata @> $9::jsonb)
                ORDER BY c.embedding <=> $3::vector ASC, c.id ASC
                LIMIT $4
            ),
            fused AS (
                SELECT
                    COALESCE(b.id, d.id) AS id,
                    (COALESCE($6::double precision / ($5::double precision + b.r_bm25), 0.0)
                     + COALESCE($7::double precision / ($5::double precision + d.r_dense), 0.0))::double precision AS rrf_score,
                    COALESCE(b.bm25_score, 0.0)::double precision AS bm25_score,
                    COALESCE(d.dense_score, 0.0)::double precision AS dense_score
                FROM bm25_ranked b
                FULL OUTER JOIN dense_ranked d ON b.id = d.id
            )
            SELECT
                c.id,
                c.doc_id,
                d.title AS doc_title,
                c.chunk_index,
                c.content,
                c.char_start,
                c.char_end,
                f.rrf_score,
                f.bm25_score,
                f.dense_score
            FROM fused f
            JOIN chunks c ON c.tenant_id = $1 AND c.id = f.id
            JOIN documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
            ORDER BY f.rrf_score DESC, c.id ASC
            LIMIT $8",
        )
        .bind(tenant_id)
        .bind(&tsquery)
        .bind(&vec_literal)
        .bind(pool_limit)
        .bind(params.rrf_k)
        .bind(params.bm25_weight)
        .bind(params.dense_weight)
        .bind(params.top_k as i64)
        .bind(metadata_filter)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| RagError::Database(format!("hybrid_rrf search failed: {e}")))?;

        Ok(rows
            .into_iter()
            .map(|r| RetrievedChunk {
                chunk_id: r.get("id"),
                doc_id: r.get("doc_id"),
                doc_title: r.get("doc_title"),
                chunk_index: r.get::<i32, _>("chunk_index") as u32,
                content: r.get("content"),
                char_start: r.get::<i32, _>("char_start") as u32,
                char_end: r.get::<i32, _>("char_end") as u32,
                score: r.get("rrf_score"),
                bm25_score: r.get("bm25_score"),
                dense_score: r.get("dense_score"),
                rerank_score: 0.0,
            })
            .collect())
    }

    pub async fn insert_query_log(&self, log: &QueryLogInsert) -> RagResult<()> {
        sqlx::query(
            "INSERT INTO query_logs (
                request_id, tenant_id, client_id, query_text, retrieval_mode, cache_hit, cache_similarity,
                top_k, retrieved_chunk_ids, cited_chunk_ids, grounding_score,
                embed_ms, cache_ms, retrieve_ms, rerank_ms, generate_ms, total_ms,
                prompt_tokens, completion_tokens, estimated_cost_usd, sampled_for_audit
             ) VALUES (
                $1, $2, $3, $4, $5, $6, $7,
                $8, $9, $10, $11,
                $12, $13, $14, $15, $16, $17,
                $18, $19, $20, $21
             )",
        )
        .bind(log.request_id)
        .bind(&log.tenant_id)
        .bind(&log.client_id)
        .bind(&log.query_text)
        .bind(log.retrieval_mode.as_str())
        .bind(log.cache_hit)
        .bind(log.cache_similarity)
        .bind(log.top_k)
        .bind(&log.retrieved_chunk_ids)
        .bind(&log.cited_chunk_ids)
        .bind(log.grounding_score)
        .bind(log.latencies.embed_ms)
        .bind(log.latencies.cache_ms)
        .bind(log.latencies.retrieve_ms)
        .bind(log.latencies.rerank_ms)
        .bind(log.latencies.generate_ms)
        .bind(log.latencies.total_ms)
        .bind(log.token_usage.prompt_tokens as i32)
        .bind(log.token_usage.completion_tokens as i32)
        .bind(log.token_usage.estimated_cost_usd)
        .bind(log.sampled_for_audit)
        .execute(&self.pool)
        .await
        .map_err(|e| RagError::Database(format!("insert query_log failed: {e}")))?;
        Ok(())
    }

    pub async fn insert_audit_result(&self, rec: &AuditResultRecord) -> RagResult<()> {
        sqlx::query(
            "INSERT INTO audit_results (
                audit_id, request_id, tenant_id, retrieval_mode, faithfulness_score,
                citation_coverage_score, unsupported_claims, total_claims,
                auditor_backend, rationale
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
        )
        .bind(rec.audit_id)
        .bind(rec.request_id)
        .bind(&rec.tenant_id)
        .bind(rec.retrieval_mode.as_str())
        .bind(rec.faithfulness_score)
        .bind(rec.citation_coverage_score)
        .bind(rec.unsupported_claims)
        .bind(rec.total_claims)
        .bind(&rec.auditor_backend)
        .bind(&rec.rationale)
        .execute(&self.pool)
        .await
        .map_err(|e| RagError::Database(format!("insert audit_result failed: {e}")))?;
        Ok(())
    }

    pub async fn count_audit_results(&self) -> RagResult<i64> {
        let row = sqlx::query("SELECT COUNT(*) AS cnt FROM audit_results")
            .fetch_one(&self.pool)
            .await
            .map_err(|e| RagError::Database(format!("count audit_results failed: {e}")))?;
        Ok(row.get("cnt"))
    }

    /// Aggregates async faithfulness and citation-coverage audit results per retrieval mode for `tenant_id`.
    pub async fn audit_summary_by_tenant(&self, tenant_id: &str) -> RagResult<TenantAuditSummary> {
        let rows = sqlx::query(
            "SELECT
                retrieval_mode,
                COUNT(*)::bigint AS audited_count,
                COALESCE(AVG(faithfulness_score), 0.0)::double precision AS avg_faithfulness,
                COALESCE(AVG(citation_coverage_score), 0.0)::double precision AS avg_citation_coverage,
                COALESCE(SUM(unsupported_claims), 0)::bigint AS total_unsupported_claims,
                COALESCE(SUM(total_claims), 0)::bigint AS total_claims
             FROM audit_results
             WHERE tenant_id = $1
             GROUP BY retrieval_mode
             ORDER BY retrieval_mode ASC",
        )
        .bind(tenant_id)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| RagError::Database(format!("audit_summary_by_tenant failed: {e}")))?;

        let mut by_mode = Vec::with_capacity(rows.len());
        let mut total_audited = 0u64;
        let mut weighted_faith = 0.0_f64;
        let mut weighted_cov = 0.0_f64;

        for r in rows {
            let cnt = r.get::<i64, _>("audited_count").max(0) as u64;
            let avg_f: f64 = r.get("avg_faithfulness");
            let avg_c: f64 = r.get("avg_citation_coverage");
            total_audited += cnt;
            weighted_faith += avg_f * cnt as f64;
            weighted_cov += avg_c * cnt as f64;
            by_mode.push(ModeAuditSummary {
                retrieval_mode: r.get("retrieval_mode"),
                audited_count: cnt,
                avg_faithfulness: avg_f,
                avg_citation_coverage: avg_c,
                total_unsupported_claims: r.get::<i64, _>("total_unsupported_claims").max(0) as u64,
                total_claims: r.get::<i64, _>("total_claims").max(0) as u64,
            });
        }

        let (overall_avg_faithfulness, overall_avg_citation_coverage) = if total_audited == 0 {
            (0.0, 0.0)
        } else {
            (
                weighted_faith / total_audited as f64,
                weighted_cov / total_audited as f64,
            )
        };

        Ok(TenantAuditSummary {
            tenant_id: tenant_id.to_string(),
            total_audited,
            overall_avg_faithfulness,
            overall_avg_citation_coverage,
            by_mode,
        })
    }

    /// Deletes a single document and its chunks for `tenant_id`, returning `(docs_deleted, chunks_deleted)`.
    pub async fn delete_document(&self, tenant_id: &str, doc_id: &str) -> RagResult<(u64, u64)> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| RagError::Database(format!("begin tx failed: {e}")))?;

        let chunks_res = sqlx::query("DELETE FROM chunks WHERE tenant_id = $1 AND doc_id = $2")
            .bind(tenant_id)
            .bind(doc_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| RagError::Database(format!("delete chunks failed: {e}")))?;

        let docs_res = sqlx::query("DELETE FROM documents WHERE tenant_id = $1 AND doc_id = $2")
            .bind(tenant_id)
            .bind(doc_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| RagError::Database(format!("delete document failed: {e}")))?;

        tx.commit()
            .await
            .map_err(|e| RagError::Database(format!("commit tx failed: {e}")))?;

        Ok((docs_res.rows_affected(), chunks_res.rows_affected()))
    }

    /// Erases all documents, chunks, query logs, and cascaded audit results for `tenant_id`.
    /// Returns `(docs_deleted, chunks_deleted, query_logs_deleted)`.
    pub async fn purge_tenant(&self, tenant_id: &str) -> RagResult<(u64, u64, u64)> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| RagError::Database(format!("begin tx failed: {e}")))?;

        let chunks_res = sqlx::query("DELETE FROM chunks WHERE tenant_id = $1")
            .bind(tenant_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| RagError::Database(format!("purge tenant chunks failed: {e}")))?;

        let docs_res = sqlx::query("DELETE FROM documents WHERE tenant_id = $1")
            .bind(tenant_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| RagError::Database(format!("purge tenant documents failed: {e}")))?;

        let logs_res = sqlx::query("DELETE FROM query_logs WHERE tenant_id = $1")
            .bind(tenant_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| RagError::Database(format!("purge tenant query_logs failed: {e}")))?;

        tx.commit()
            .await
            .map_err(|e| RagError::Database(format!("commit tx failed: {e}")))?;

        Ok((
            docs_res.rows_affected(),
            chunks_res.rows_affected(),
            logs_res.rows_affected(),
        ))
    }

    /// Lists indexed documents for `tenant_id` with chunk counts and metadata, ordered by most recently updated.
    pub async fn list_documents(
        &self,
        tenant_id: &str,
        limit: usize,
        offset: usize,
    ) -> RagResult<DocumentListPage> {
        let total_row =
            sqlx::query("SELECT COUNT(*)::bigint AS cnt FROM documents WHERE tenant_id = $1")
                .bind(tenant_id)
                .fetch_one(&self.pool)
                .await
                .map_err(|e| RagError::Database(format!("count documents failed: {e}")))?;
        let total_documents = total_row.get::<i64, _>("cnt").max(0) as u64;

        let rows = sqlx::query(
            "SELECT
                d.doc_id,
                d.title,
                d.metadata,
                to_char(d.updated_at AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS\"Z\"') AS updated_at,
                COUNT(c.id)::bigint AS chunk_count
             FROM documents d
             LEFT JOIN chunks c ON c.tenant_id = d.tenant_id AND c.doc_id = d.doc_id
             WHERE d.tenant_id = $1
             GROUP BY d.tenant_id, d.doc_id, d.title, d.metadata, d.updated_at
             ORDER BY d.updated_at DESC, d.doc_id ASC
             LIMIT $2 OFFSET $3",
        )
        .bind(tenant_id)
        .bind(limit as i64)
        .bind(offset as i64)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| RagError::Database(format!("list_documents failed: {e}")))?;

        let documents = rows
            .into_iter()
            .map(|r| DocumentListItem {
                doc_id: r.get("doc_id"),
                title: r.get("title"),
                chunk_count: r.get::<i64, _>("chunk_count").max(0) as u64,
                metadata: r.get("metadata"),
                updated_at: r.get("updated_at"),
            })
            .collect();

        Ok(DocumentListPage {
            total_documents,
            documents,
        })
    }
}

pub fn vector_to_pg_literal(vec: &[f32]) -> String {
    let mut out = String::with_capacity(vec.len() * 10 + 2);
    out.push('[');
    for (i, val) in vec.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        use std::fmt::Write;
        let _ = write!(out, "{val:.6}");
    }
    out.push(']');
    out
}

/// Maximum OR-chained terms passed to PostgreSQL `to_tsquery` to prevent O(N*|Q|)
/// `ts_rank_cd` blowup on paragraph-length queries (e.g., BEIR ArguAna, pasted logs).
const MAX_FTS_QUERY_TERMS: usize = 16;

/// Converts a natural-language query into a syntax-safe PostgreSQL OR-based tsquery string
/// (matching BM25-style partial overlap while avoiding strict-AND zero-hit failures).
/// Long queries are capped to the top `MAX_FTS_QUERY_TERMS` longest (most specific) tokens.
pub fn build_or_tsquery(query: &str) -> String {
    let mut seen = std::collections::HashSet::new();
    let mut terms = Vec::new();
    for raw in query.split(|c: char| !c.is_alphanumeric()) {
        let lower = raw.to_ascii_lowercase();
        if lower.len() < 2 || is_fts_stopword(&lower) {
            continue;
        }
        if seen.insert(lower.clone()) {
            terms.push(lower);
        }
    }
    if terms.len() > MAX_FTS_QUERY_TERMS {
        // Select the longest (highest-specificity) terms as a fast, zero-IO IDF proxy
        // while preserving original order among selected terms.
        let mut indexed: Vec<(usize, usize)> = terms
            .iter()
            .enumerate()
            .map(|(i, t)| (i, t.len()))
            .collect();
        indexed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed.truncate(MAX_FTS_QUERY_TERMS);
        indexed.sort_by_key(|(i, _)| *i);
        terms = indexed.into_iter().map(|(i, _)| terms[i].clone()).collect();
    }
    terms.join(" | ")
}

fn is_fts_stopword(w: &str) -> bool {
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
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_literal_formatting() {
        assert_eq!(vector_to_pg_literal(&[0.5, -1.25]), "[0.500000,-1.250000]");
    }

    #[test]
    fn test_build_or_tsquery_sanitizes_punctuation() {
        let q = build_or_tsquery("How does pgvector's HNSW index compare to BM25? (2025!)");
        assert_eq!(q, "pgvector | hnsw | index | compare | to | bm25 | 2025");
    }

    #[test]
    fn test_build_or_tsquery_caps_long_paragraph_queries() {
        let long = (0..40)
            .map(|i| format!("token{i:02}word"))
            .collect::<Vec<_>>()
            .join(" ");
        let q = build_or_tsquery(&long);
        assert_eq!(q.split(" | ").count(), MAX_FTS_QUERY_TERMS);
    }
}
