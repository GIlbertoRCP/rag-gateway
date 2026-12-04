use std::time::Duration;

use anyhow::Result;
use rag_cache::RedisBackend;
use rag_core::{AuditResultRecord, GatewayConfig};
use rag_ml::build_llm;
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
        group = %cfg.audit_consumer_group,
        consumer = %cfg.audit_consumer_name,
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

    let mut shutdown = Box::pin(shutdown_signal());

    loop {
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
                            let req_id = msg.event.request_id;
                            match auditor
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
                                            if let Err(e) = cache
                                                .ack_audit_event(&cfg.audit_consumer_group, &msg.stream_id)
                                                .await
                                            {
                                                tracing::error!(%req_id, stream_id = %msg.stream_id, "XACK failed: {e}");
                                            } else {
                                                tracing::info!(
                                                    %req_id,
                                                    mode = %rec.retrieval_mode,
                                                    faithfulness = rec.faithfulness_score,
                                                    citation_coverage = rec.citation_coverage_score,
                                                    unsupported_claims = rec.unsupported_claims,
                                                    "Persisted async faithfulness audit"
                                                );
                                            }
                                        }
                                        Err(e) => {
                                            tracing::error!(%req_id, "Failed to insert audit_result: {e}");
                                        }
                                    }
                                }
                                Err(e) => {
                                    tracing::error!(%req_id, "Faithfulness audit evaluation failed: {e}");
                                }
                            }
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
