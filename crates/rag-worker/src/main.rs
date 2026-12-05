use std::collections::HashMap;
use std::time::Duration;

use anyhow::Result;
use rag_cache::{RedisBackend, StreamAuditMessage};
use rag_core::{AuditResultRecord, GatewayConfig};
use rag_ml::{build_llm, LlmGenerator};
use rag_store::PgStore;
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .json()
        .init();

    let cfg = GatewayConfig::from_env();
    tracing::info!(
        stream = %cfg.audit_stream_key,
        dlq = %cfg.audit_dlq_stream_key,
        group = %cfg.audit_consumer_group,
        consumer = %cfg.audit_consumer_name,
        reclaim_idle_ms = cfg.audit_reclaim_idle_ms,
        max_retries = cfg.audit_max_retries,
        llm_backend = %cfg.llm_backend,
        "Starting rag-worker async faithfulness auditor"
    );

    let store = PgStore::connect(&cfg.database_url, 8).await?;
    store.run_migrations().await?;

    let cache = RedisBackend::connect(
        &cfg.redis_url,
        cfg.semantic_cache_threshold,
        cfg.semantic_cache_ttl_secs,
        cfg.audit_stream_key.clone(),
    )
    .await?;
    cache
        .ensure_consumer_group(&cfg.audit_consumer_group)
        .await?;

    let auditor = build_llm(&cfg)?;
    let mut retries: HashMap<String, u32> = HashMap::new();
    let mut poll_tick: u64 = 0;

    let mut shutdown = Box::pin(shutdown_signal());

    loop {
        poll_tick = poll_tick.wrapping_add(1);

        // Periodically reclaim stale pending entries from crashed sibling workers via XAUTOCLAIM.
        if poll_tick.is_multiple_of(5) {
            match cache
                .reclaim_stale_audits(
                    &cfg.audit_consumer_group,
                    &cfg.audit_consumer_name,
                    cfg.audit_reclaim_idle_ms,
                    10,
                )
                .await
            {
                Ok(reclaimed) if !reclaimed.is_empty() => {
                    tracing::warn!(
                        count = reclaimed.len(),
                        "Reclaimed stale pending audit events via XAUTOCLAIM"
                    );
                    for msg in reclaimed {
                        process_message(&cfg, &store, &cache, auditor.as_ref(), &mut retries, msg)
                            .await;
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!("XAUTOCLAIM poll failed (will retry): {e}");
                }
            }
        }

        tokio::select! {
            _ = &mut shutdown => {
                tracing::info!("Received shutdown signal; stopping rag-worker");
                break;
            }
            batch = cache.read_audit_batch(
                &cfg.audit_consumer_group,
                &cfg.audit_consumer_name,
                10,
                2000,
            ) => {
                match batch {
                    Ok(messages) => {
                        for msg in messages {
                            process_message(&cfg, &store, &cache, auditor.as_ref(), &mut retries, msg).await;
                        }
                    }
                    Err(e) => {
                        tracing::error!("Error reading from Redis Stream: {e}");
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    }
                }
            }
        }
    }

    Ok(())
}

async fn process_message(
    cfg: &GatewayConfig,
    store: &PgStore,
    cache: &RedisBackend,
    auditor: &dyn LlmGenerator,
    retries: &mut HashMap<String, u32>,
    msg: StreamAuditMessage,
) {
    let req_id = msg.event.request_id;
    let stream_id = msg.stream_id.clone();

    let result: Result<(), String> = match auditor
        .audit_faithfulness(
            &msg.event.query,
            &msg.event.answer,
            &msg.event.retrieved_chunks,
        )
        .await
    {
        Ok(eval) => {
            let rec = AuditResultRecord {
                audit_id: Uuid::new_v4(),
                request_id: req_id,
                tenant_id: msg.event.tenant_id.clone(),
                retrieval_mode: msg.event.retrieval_mode,
                faithfulness_score: eval.faithfulness_score,
                citation_coverage_score: eval.citation_coverage_score,
                unsupported_claims: eval.unsupported_claims,
                total_claims: eval.total_claims,
                auditor_backend: eval.auditor_backend,
                rationale: eval.rationale,
            };
            match store.insert_audit_result(&rec).await {
                Ok(()) => {
                    tracing::info!(
                        %req_id,
                        tenant_id = %rec.tenant_id,
                        trace_id = %msg.event.trace_id,
                        mode = %rec.retrieval_mode,
                        faithfulness = rec.faithfulness_score,
                        citation_coverage = rec.citation_coverage_score,
                        unsupported_claims = rec.unsupported_claims,
                        "Persisted async faithfulness audit"
                    );
                    Ok(())
                }
                Err(e) => Err(format!("insert audit_result failed: {e}")),
            }
        }
        Err(e) => Err(format!("faithfulness evaluation failed: {e}")),
    };

    match result {
        Ok(()) => {
            retries.remove(&stream_id);
            if let Err(e) = cache
                .ack_audit_event(&cfg.audit_consumer_group, &stream_id)
                .await
            {
                tracing::error!(%req_id, %stream_id, "XACK failed: {e}");
            }
        }
        Err(err_msg) => {
            let attempts = retries.entry(stream_id.clone()).or_insert(0);
            *attempts += 1;
            let current = *attempts;
            tracing::error!(%req_id, %stream_id, attempts = current, "{err_msg}");

            if current >= cfg.audit_max_retries {
                match cache
                    .send_to_dlq(&cfg.audit_dlq_stream_key, &stream_id, &msg.event, &err_msg)
                    .await
                {
                    Ok(dlq_id) => {
                        tracing::warn!(
                            %req_id,
                            %stream_id,
                            %dlq_id,
                            dlq = %cfg.audit_dlq_stream_key,
                            "Moved poison-pill audit event to Dead-Letter Queue"
                        );
                        retries.remove(&stream_id);
                        let _ = cache
                            .ack_audit_event(&cfg.audit_consumer_group, &stream_id)
                            .await;
                    }
                    Err(e) => {
                        tracing::error!(%req_id, %stream_id, "Failed to write to DLQ: {e}");
                    }
                }
            }
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
