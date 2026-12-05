use std::collections::HashMap;

use rag_core::{
    escape_redis_tag, AuditEvent, CachedAnswer, RagError, RagResult, RetrievalMode, EMBEDDING_DIM,
};
use redis::aio::ConnectionManager;
use redis::Value;
use uuid::Uuid;

const CACHE_INDEX_NAME: &str = "idx:rag_cache_v2";
const CACHE_KEY_PREFIX: &str = "rag:cache:v2:";

#[derive(Debug, Clone)]
pub struct SemanticCacheHit {
    pub similarity: f64,
    pub cached_query: String,
    pub answer: CachedAnswer,
}

#[derive(Debug, Clone)]
pub struct StreamAuditMessage {
    pub stream_id: String,
    pub event: AuditEvent,
}

#[derive(Clone)]
pub struct RedisBackend {
    conn: ConnectionManager,
    similarity_threshold: f64,
    ttl_secs: u64,
    stream_key: String,
}

impl RedisBackend {
    pub async fn connect(
        redis_url: &str,
        similarity_threshold: f64,
        ttl_secs: u64,
        stream_key: String,
    ) -> RagResult<Self> {
        let client = redis::Client::open(redis_url)
            .map_err(|e| RagError::Cache(format!("invalid Redis URL: {e}")))?;
        let conn = ConnectionManager::new(client)
            .await
            .map_err(|e| RagError::Cache(format!("failed to connect to Redis: {e}")))?;
        Ok(Self {
            conn,
            similarity_threshold,
            ttl_secs,
            stream_key,
        })
    }

    pub async fn ping(&self) -> bool {
        let mut conn = self.conn.clone();
        redis::cmd("PING")
            .query_async::<String>(&mut conn)
            .await
            .is_ok()
    }

    /// Creates the RediSearch HNSW vector index for semantic caching if it does not already exist.
    pub async fn ensure_semantic_index(&self) -> RagResult<()> {
        let mut conn = self.conn.clone();
        let res: redis::RedisResult<Value> = redis::cmd("FT.CREATE")
            .arg(CACHE_INDEX_NAME)
            .arg("ON")
            .arg("HASH")
            .arg("PREFIX")
            .arg(1)
            .arg(CACHE_KEY_PREFIX)
            .arg("SCHEMA")
            .arg("tenant_id")
            .arg("TAG")
            .arg("mode")
            .arg("TAG")
            .arg("query_text")
            .arg("TEXT")
            .arg("response_json")
            .arg("TEXT")
            .arg("embedding")
            .arg("VECTOR")
            .arg("HNSW")
            .arg(6)
            .arg("TYPE")
            .arg("FLOAT32")
            .arg("DIM")
            .arg(EMBEDDING_DIM)
            .arg("DISTANCE_METRIC")
            .arg("COSINE")
            .query_async(&mut conn)
            .await;

        match res {
            Ok(_) => {
                tracing::info!("Created RediSearch semantic cache HNSW index '{CACHE_INDEX_NAME}'");
                Ok(())
            }
            Err(e)
                if e.to_string()
                    .to_ascii_lowercase()
                    .contains("already exists") =>
            {
                tracing::debug!(
                    "RediSearch semantic cache index '{CACHE_INDEX_NAME}' already exists"
                );
                Ok(())
            }
            Err(e) => Err(RagError::Cache(format!(
                "FT.CREATE failed (ensure redis-stack-server is running): {e}"
            ))),
        }
    }

    /// Searches Redis Stack HNSW index for the nearest cached query in the same tenant and retrieval mode.
    /// Returns a hit if cosine similarity >= `threshold_override.unwrap_or(self.similarity_threshold)`.
    pub async fn lookup_semantic_cache(
        &self,
        tenant_id: &str,
        embedding: &[f32],
        mode: RetrievalMode,
        threshold_override: Option<f64>,
    ) -> RagResult<Option<SemanticCacheHit>> {
        let mut conn = self.conn.clone();
        let vec_bytes = f32_slice_to_le_bytes(embedding);
        let filter = format!(
            "(@tenant_id:{{{}}} @mode:{{{}}})=>[KNN 1 @embedding $vec AS score]",
            escape_redis_tag(tenant_id),
            mode.as_redis_tag()
        );

        let val: Value = match redis::cmd("FT.SEARCH")
            .arg(CACHE_INDEX_NAME)
            .arg(&filter)
            .arg("PARAMS")
            .arg(2)
            .arg("vec")
            .arg(vec_bytes)
            .arg("SORTBY")
            .arg("score")
            .arg("ASC")
            .arg("RETURN")
            .arg(3)
            .arg("score")
            .arg("query_text")
            .arg("response_json")
            .arg("DIALECT")
            .arg(2)
            .query_async(&mut conn)
            .await
        {
            Ok(v) => v,
            Err(e) if e.to_string().to_ascii_lowercase().contains("such index") => {
                tracing::warn!(
                    "RediSearch index '{CACHE_INDEX_NAME}' missing (ephemeral Redis restart); recreating"
                );
                self.ensure_semantic_index().await?;
                return Ok(None);
            }
            Err(e) => {
                return Err(RagError::Cache(format!(
                    "FT.SEARCH semantic cache lookup failed: {e}"
                )));
            }
        };

        let Some(fields) = parse_ft_search_top1(&val) else {
            return Ok(None);
        };

        let dist: f64 = fields
            .get("score")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(2.0);
        let similarity = (1.0 - dist).clamp(-1.0, 1.0);
        let effective_threshold = threshold_override
            .filter(|t| *t > 0.0 && *t <= 1.0)
            .unwrap_or(self.similarity_threshold);

        if similarity < effective_threshold {
            return Ok(None);
        }

        let Some(json_str) = fields.get("response_json") else {
            return Ok(None);
        };
        let answer: CachedAnswer = serde_json::from_str(json_str)
            .map_err(|e| RagError::Cache(format!("corrupt cached response JSON: {e}")))?;
        let cached_query = fields.get("query_text").cloned().unwrap_or_default();

        Ok(Some(SemanticCacheHit {
            similarity,
            cached_query,
            answer,
        }))
    }

    /// Stores a query embedding and grounded response into Redis Stack with TTL expiration, scoped to `tenant_id`.
    pub async fn store_semantic_cache(
        &self,
        tenant_id: &str,
        query_text: &str,
        embedding: &[f32],
        mode: RetrievalMode,
        payload: &CachedAnswer,
    ) -> RagResult<()> {
        let mut conn = self.conn.clone();
        let key = format!("{CACHE_KEY_PREFIX}{}", Uuid::new_v4());
        let vec_bytes = f32_slice_to_le_bytes(embedding);
        let response_json = serde_json::to_string(payload)
            .map_err(|e| RagError::Cache(format!("serialize cache payload failed: {e}")))?;

        let _: () = redis::cmd("HSET")
            .arg(&key)
            .arg("tenant_id")
            .arg(tenant_id)
            .arg("mode")
            .arg(mode.as_redis_tag())
            .arg("query_text")
            .arg(query_text)
            .arg("response_json")
            .arg(&response_json)
            .arg("embedding")
            .arg(vec_bytes)
            .query_async(&mut conn)
            .await
            .map_err(|e| RagError::Cache(format!("HSET semantic cache failed: {e}")))?;

        let _: () = redis::cmd("EXPIRE")
            .arg(&key)
            .arg(self.ttl_secs)
            .query_async(&mut conn)
            .await
            .map_err(|e| RagError::Cache(format!("EXPIRE semantic cache failed: {e}")))?;

        Ok(())
    }

    /// Invalidates all semantic cache entries belonging strictly to `tenant_id` without affecting other tenants.
    pub async fn invalidate_tenant_cache(&self, tenant_id: &str) -> RagResult<u64> {
        let mut conn = self.conn.clone();
        let filter = format!("@tenant_id:{{{}}}", escape_redis_tag(tenant_id));
        let mut total_deleted = 0u64;

        loop {
            let val: Value = match redis::cmd("FT.SEARCH")
                .arg(CACHE_INDEX_NAME)
                .arg(&filter)
                .arg("NOCONTENT")
                .arg("LIMIT")
                .arg(0)
                .arg(1000)
                .query_async(&mut conn)
                .await
            {
                Ok(v) => v,
                Err(e) if e.to_string().to_ascii_lowercase().contains("such index") => {
                    return Ok(total_deleted);
                }
                Err(e) => {
                    return Err(RagError::Cache(format!(
                        "FT.SEARCH tenant cache invalidation failed: {e}"
                    )));
                }
            };

            let keys = parse_ft_search_nocontent_keys(&val);
            if keys.is_empty() {
                break;
            }
            let batch_len = keys.len();
            let mut del_cmd = redis::cmd("DEL");
            for k in &keys {
                del_cmd.arg(k);
            }
            let deleted: u64 = del_cmd
                .query_async(&mut conn)
                .await
                .map_err(|e| RagError::Cache(format!("DEL tenant cache keys failed: {e}")))?;
            total_deleted += deleted;

            if batch_len < 1000 {
                break;
            }
        }

        Ok(total_deleted)
    }

    /// Publishes a sampled request onto the Redis Stream for async faithfulness auditing.
    pub async fn publish_audit_event(&self, event: &AuditEvent) -> RagResult<String> {
        let mut conn = self.conn.clone();
        let payload = serde_json::to_string(event)
            .map_err(|e| RagError::Cache(format!("serialize audit event failed: {e}")))?;

        let id: String = redis::cmd("XADD")
            .arg(&self.stream_key)
            .arg("MAXLEN")
            .arg("~")
            .arg(10_000)
            .arg("*")
            .arg("payload")
            .arg(&payload)
            .query_async(&mut conn)
            .await
            .map_err(|e| RagError::Cache(format!("XADD audit stream failed: {e}")))?;

        Ok(id)
    }

    /// Ensures the Redis Stream and Consumer Group exist for `rag-worker`.
    pub async fn ensure_consumer_group(&self, group: &str) -> RagResult<()> {
        let mut conn = self.conn.clone();
        let res: redis::RedisResult<Value> = redis::cmd("XGROUP")
            .arg("CREATE")
            .arg(&self.stream_key)
            .arg(group)
            .arg("0")
            .arg("MKSTREAM")
            .query_async(&mut conn)
            .await;

        match res {
            Ok(_) => {
                tracing::info!(
                    "Created Redis Stream consumer group '{group}' on '{}'",
                    self.stream_key
                );
                Ok(())
            }
            Err(e) if e.to_string().contains("BUSYGROUP") => Ok(()),
            Err(e) => Err(RagError::Cache(format!("XGROUP CREATE failed: {e}"))),
        }
    }

    /// Reads up to `count` pending audit events using `XREADGROUP` with blocking timeout.
    pub async fn read_audit_batch(
        &self,
        group: &str,
        consumer: &str,
        count: usize,
        block_ms: usize,
    ) -> RagResult<Vec<StreamAuditMessage>> {
        let mut conn = self.conn.clone();
        let val: Value = match redis::cmd("XREADGROUP")
            .arg("GROUP")
            .arg(group)
            .arg(consumer)
            .arg("COUNT")
            .arg(count)
            .arg("BLOCK")
            .arg(block_ms)
            .arg("STREAMS")
            .arg(&self.stream_key)
            .arg(">")
            .query_async(&mut conn)
            .await
        {
            Ok(v) => v,
            Err(e) if e.to_string().contains("NOGROUP") => {
                tracing::warn!(
                    "Redis consumer group '{group}' missing (ephemeral Redis restart); recreating"
                );
                self.ensure_consumer_group(group).await?;
                return Ok(Vec::new());
            }
            Err(e) => return Err(RagError::Cache(format!("XREADGROUP failed: {e}"))),
        };

        Ok(parse_xreadgroup_messages(&val))
    }

    /// Acknowledges a processed audit event so it is removed from the PEL.
    pub async fn ack_audit_event(&self, group: &str, stream_id: &str) -> RagResult<()> {
        let mut conn = self.conn.clone();
        let _: i64 = redis::cmd("XACK")
            .arg(&self.stream_key)
            .arg(group)
            .arg(stream_id)
            .query_async(&mut conn)
            .await
            .map_err(|e| RagError::Cache(format!("XACK failed: {e}")))?;
        Ok(())
    }

    /// Reclaims stale unacknowledged entries from crashed workers via `XAUTOCLAIM`.
    pub async fn reclaim_stale_audits(
        &self,
        group: &str,
        consumer: &str,
        min_idle_ms: u64,
        count: usize,
    ) -> RagResult<Vec<StreamAuditMessage>> {
        let mut conn = self.conn.clone();
        let val: Value = match redis::cmd("XAUTOCLAIM")
            .arg(&self.stream_key)
            .arg(group)
            .arg(consumer)
            .arg(min_idle_ms)
            .arg("0-0")
            .arg("COUNT")
            .arg(count)
            .query_async(&mut conn)
            .await
        {
            Ok(v) => v,
            Err(e) if e.to_string().contains("NOGROUP") => {
                tracing::warn!(
                    "Redis consumer group '{group}' missing during XAUTOCLAIM; recreating"
                );
                self.ensure_consumer_group(group).await?;
                return Ok(Vec::new());
            }
            Err(e) => return Err(RagError::Cache(format!("XAUTOCLAIM failed: {e}"))),
        };
        Ok(parse_xautoclaim_messages(&val))
    }

    /// Routes poison-pill events that exceeded max retries to a Redis Dead-Letter Queue stream.
    pub async fn send_to_dlq(
        &self,
        dlq_key: &str,
        original_stream_id: &str,
        event: &AuditEvent,
        error_reason: &str,
    ) -> RagResult<String> {
        let mut conn = self.conn.clone();
        let payload = serde_json::to_string(event)
            .map_err(|e| RagError::Cache(format!("serialize DLQ audit event failed: {e}")))?;
        let id: String = redis::cmd("XADD")
            .arg(dlq_key)
            .arg("MAXLEN")
            .arg("~")
            .arg(10_000)
            .arg("*")
            .arg("original_id")
            .arg(original_stream_id)
            .arg("error")
            .arg(error_reason)
            .arg("payload")
            .arg(&payload)
            .query_async(&mut conn)
            .await
            .map_err(|e| RagError::Cache(format!("XADD DLQ failed: {e}")))?;
        Ok(id)
    }
}

pub fn f32_slice_to_le_bytes(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn value_to_string(v: &Value) -> Option<String> {
    match v {
        Value::BulkString(b) => String::from_utf8(b.clone()).ok(),
        Value::SimpleString(s) => Some(s.clone()),
        Value::Int(i) => Some(i.to_string()),
        Value::Double(d) => Some(d.to_string()),
        _ => None,
    }
}

/// Parses RESP2 `FT.SEARCH ... NOCONTENT` array: `[total_count, key1, key2, ...]`.
fn parse_ft_search_nocontent_keys(val: &Value) -> Vec<String> {
    let Value::Array(items) = val else {
        return Vec::new();
    };
    if items.len() <= 1 {
        return Vec::new();
    }
    items[1..].iter().filter_map(value_to_string).collect()
}

/// Parses RESP2 `FT.SEARCH` array: `[total_count, doc_key, [field, val, ...]]`.
fn parse_ft_search_top1(val: &Value) -> Option<HashMap<String, String>> {
    let Value::Array(items) = val else {
        return None;
    };
    if items.len() < 3 {
        return None;
    }
    if let Value::Int(0) = items[0] {
        return None;
    }
    let Value::Array(kv) = &items[2] else {
        return None;
    };
    let mut map = HashMap::new();
    let mut iter = kv.iter();
    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
        if let (Some(ks), Some(vs)) = (value_to_string(k), value_to_string(v)) {
            map.insert(ks, vs);
        }
    }
    Some(map)
}

/// Parses RESP2 `XAUTOCLAIM` response: `[next_start_id, [[entry_id, [field, val, ...]], ...], deleted_ids]`.
fn parse_xautoclaim_messages(val: &Value) -> Vec<StreamAuditMessage> {
    let mut out = Vec::new();
    let Value::Array(parts) = val else {
        return out;
    };
    if parts.len() < 2 {
        return out;
    }
    let Value::Array(entries) = &parts[1] else {
        return out;
    };
    parse_stream_entries(entries, &mut out);
    out
}

/// Parses RESP2 `XREADGROUP` response: `[[stream_key, [[entry_id, [field, val, ...]], ...]]]`.
fn parse_xreadgroup_messages(val: &Value) -> Vec<StreamAuditMessage> {
    let mut out = Vec::new();
    let Value::Array(streams) = val else {
        return out;
    };
    for stream in streams {
        let Value::Array(stream_parts) = stream else {
            continue;
        };
        if stream_parts.len() < 2 {
            continue;
        }
        let Value::Array(entries) = &stream_parts[1] else {
            continue;
        };
        parse_stream_entries(entries, &mut out);
    }
    out
}

fn parse_stream_entries(entries: &[Value], out: &mut Vec<StreamAuditMessage>) {
    for entry in entries {
        let Value::Array(entry_parts) = entry else {
            continue;
        };
        if entry_parts.len() < 2 {
            continue;
        }
        let Some(stream_id) = value_to_string(&entry_parts[0]) else {
            continue;
        };
        let Value::Array(kv) = &entry_parts[1] else {
            continue;
        };
        let mut iter = kv.iter();
        while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
            if value_to_string(k).as_deref() == Some("payload") {
                if let Some(json_str) = value_to_string(v) {
                    match serde_json::from_str::<AuditEvent>(&json_str) {
                        Ok(event) => out.push(StreamAuditMessage {
                            stream_id: stream_id.clone(),
                            event,
                        }),
                        Err(e) => {
                            tracing::warn!("Skipping unparseable audit event {stream_id}: {e}");
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f32_le_bytes_length() {
        let bytes = f32_slice_to_le_bytes(&[1.0_f32, 0.5_f32, -2.0_f32]);
        assert_eq!(bytes.len(), 12);
    }

    #[test]
    fn test_parse_ft_search_top1_extracts_fields() {
        let val = Value::Array(vec![
            Value::Int(1),
            Value::BulkString(b"rag:cache:123".to_vec()),
            Value::Array(vec![
                Value::BulkString(b"score".to_vec()),
                Value::BulkString(b"0.04".to_vec()),
                Value::BulkString(b"query_text".to_vec()),
                Value::BulkString(b"test query".to_vec()),
            ]),
        ]);
        let fields = parse_ft_search_top1(&val).expect("parsed fields");
        assert_eq!(fields.get("score").map(String::as_str), Some("0.04"));
        assert_eq!(
            fields.get("query_text").map(String::as_str),
            Some("test query")
        );
    }

    #[test]
    fn test_parse_ft_search_nocontent_keys() {
        let val = Value::Array(vec![
            Value::Int(2),
            Value::BulkString(b"rag:cache:v2:abc".to_vec()),
            Value::BulkString(b"rag:cache:v2:def".to_vec()),
        ]);
        let keys = parse_ft_search_nocontent_keys(&val);
        assert_eq!(keys, vec!["rag:cache:v2:abc", "rag:cache:v2:def"]);
    }
}
