use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use hdrhistogram::Histogram;
use rag_proto::v1 as pb;

use crate::types::{StageLatenciesMs, TokenUsage};

#[derive(Debug, Clone, Default)]
pub struct LatencySnapshot {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub count: u64,
}

impl LatencySnapshot {
    pub fn to_proto(&self) -> pb::LatencyPercentiles {
        pb::LatencyPercentiles {
            p50_ms: self.p50_ms,
            p95_ms: self.p95_ms,
            p99_ms: self.p99_ms,
            count: self.count,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MetricsSnapshot {
    pub total_requests: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_hit_rate: f64,
    pub rate_limited_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub estimated_tokens_saved: u64,
    pub estimated_cost_saved_usd: f64,
    pub embed_latency: LatencySnapshot,
    pub cache_latency: LatencySnapshot,
    pub retrieve_latency: LatencySnapshot,
    pub rerank_latency: LatencySnapshot,
    pub generate_latency: LatencySnapshot,
    pub total_latency: LatencySnapshot,
    pub ttft_latency: LatencySnapshot,
    pub adaptive_rerank_triggered: u64,
    pub adaptive_rerank_skipped: u64,
    pub cache_circuit_bypasses: u64,
    pub cache_circuit_state: String,
}

impl MetricsSnapshot {
    pub fn to_proto(&self) -> pb::GetMetricsResponse {
        pb::GetMetricsResponse {
            total_requests: self.total_requests,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            cache_hit_rate: self.cache_hit_rate,
            rate_limited_requests: self.rate_limited_requests,
            total_prompt_tokens: self.total_prompt_tokens,
            total_completion_tokens: self.total_completion_tokens,
            estimated_tokens_saved: self.estimated_tokens_saved,
            estimated_cost_saved_usd: self.estimated_cost_saved_usd,
            embed_latency: Some(self.embed_latency.to_proto()),
            cache_latency: Some(self.cache_latency.to_proto()),
            retrieve_latency: Some(self.retrieve_latency.to_proto()),
            rerank_latency: Some(self.rerank_latency.to_proto()),
            generate_latency: Some(self.generate_latency.to_proto()),
            total_latency: Some(self.total_latency.to_proto()),
            adaptive_rerank_triggered: self.adaptive_rerank_triggered,
            adaptive_rerank_skipped: self.adaptive_rerank_skipped,
            ttft_latency: Some(self.ttft_latency.to_proto()),
            cache_circuit_bypasses: self.cache_circuit_bypasses,
            cache_circuit_state: self.cache_circuit_state.clone(),
        }
    }

    /// Renders this telemetry snapshot in Prometheus Text Exposition Format (0.0.4).
    pub fn to_prometheus_text(&self) -> String {
        let mut out = String::with_capacity(2048);

        let _ = writeln!(
            out,
            "# HELP rag_gateway_requests_total Total RAG query requests processed."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_requests_total counter");
        let _ = writeln!(out, "rag_gateway_requests_total {}", self.total_requests);

        let _ = writeln!(
            out,
            "# HELP rag_gateway_cache_hits_total Semantic cache hits served without Postgres or LLM."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_cache_hits_total counter");
        let _ = writeln!(out, "rag_gateway_cache_hits_total {}", self.cache_hits);

        let _ = writeln!(
            out,
            "# HELP rag_gateway_cache_misses_total Semantic cache misses requiring retrieval."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_cache_misses_total counter");
        let _ = writeln!(out, "rag_gateway_cache_misses_total {}", self.cache_misses);

        let _ = writeln!(
            out,
            "# HELP rag_gateway_cache_hit_rate Fraction of queries served from semantic cache."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_cache_hit_rate gauge");
        let _ = writeln!(out, "rag_gateway_cache_hit_rate {:.6}", self.cache_hit_rate);

        let _ = writeln!(
            out,
            "# HELP rag_gateway_rate_limited_total Requests rejected by per-tenant token-bucket limiter."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_rate_limited_total counter");
        let _ = writeln!(
            out,
            "rag_gateway_rate_limited_total {}",
            self.rate_limited_requests
        );

        let _ = writeln!(
            out,
            "# HELP rag_gateway_tokens_total Cumulative LLM tokens consumed or saved by cache."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_tokens_total counter");
        let _ = writeln!(
            out,
            "rag_gateway_tokens_total{{type=\"prompt\"}} {}",
            self.total_prompt_tokens
        );
        let _ = writeln!(
            out,
            "rag_gateway_tokens_total{{type=\"completion\"}} {}",
            self.total_completion_tokens
        );
        let _ = writeln!(
            out,
            "rag_gateway_tokens_total{{type=\"saved\"}} {}",
            self.estimated_tokens_saved
        );

        let _ = writeln!(
            out,
            "# HELP rag_gateway_estimated_cost_saved_usd Cumulative estimated LLM spend avoided by semantic cache."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_estimated_cost_saved_usd gauge");
        let _ = writeln!(
            out,
            "rag_gateway_estimated_cost_saved_usd {:.6}",
            self.estimated_cost_saved_usd
        );

        let _ = writeln!(
            out,
            "# HELP rag_gateway_adaptive_rerank_total Confidence-gated cross-encoder routing decisions."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_adaptive_rerank_total counter");
        let _ = writeln!(
            out,
            "rag_gateway_adaptive_rerank_total{{decision=\"triggered\"}} {}",
            self.adaptive_rerank_triggered
        );
        let _ = writeln!(
            out,
            "rag_gateway_adaptive_rerank_total{{decision=\"skipped\"}} {}",
            self.adaptive_rerank_skipped
        );

        let _ = writeln!(
            out,
            "# HELP rag_gateway_cache_circuit_bypasses_total Cache lookups skipped fail-open while circuit breaker is open."
        );
        let _ = writeln!(
            out,
            "# TYPE rag_gateway_cache_circuit_bypasses_total counter"
        );
        let _ = writeln!(
            out,
            "rag_gateway_cache_circuit_bypasses_total {}",
            self.cache_circuit_bypasses
        );

        let _ = writeln!(
            out,
            "# HELP rag_gateway_cache_circuit_state Active state of the Redis semantic cache circuit breaker (1=active)."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_cache_circuit_state gauge");
        for state in ["closed", "open", "half_open"] {
            let active = u8::from(self.cache_circuit_state == state);
            let _ = writeln!(
                out,
                "rag_gateway_cache_circuit_state{{state=\"{state}\"}} {active}"
            );
        }

        let _ = writeln!(
            out,
            "# HELP rag_gateway_stage_latency_ms HDR-histogram stage latency percentiles in milliseconds."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_stage_latency_ms gauge");
        let stages = [
            ("embed", &self.embed_latency),
            ("cache", &self.cache_latency),
            ("retrieve", &self.retrieve_latency),
            ("rerank", &self.rerank_latency),
            ("generate", &self.generate_latency),
            ("ttft", &self.ttft_latency),
            ("total", &self.total_latency),
        ];
        for (stage, lat) in &stages {
            let _ = writeln!(
                out,
                "rag_gateway_stage_latency_ms{{stage=\"{stage}\",quantile=\"0.5\"}} {:.3}",
                lat.p50_ms
            );
            let _ = writeln!(
                out,
                "rag_gateway_stage_latency_ms{{stage=\"{stage}\",quantile=\"0.95\"}} {:.3}",
                lat.p95_ms
            );
            let _ = writeln!(
                out,
                "rag_gateway_stage_latency_ms{{stage=\"{stage}\",quantile=\"0.99\"}} {:.3}",
                lat.p99_ms
            );
        }

        let _ = writeln!(
            out,
            "# HELP rag_gateway_stage_latency_count Sample count recorded per pipeline stage."
        );
        let _ = writeln!(out, "# TYPE rag_gateway_stage_latency_count counter");
        for (stage, lat) in &stages {
            let _ = writeln!(
                out,
                "rag_gateway_stage_latency_count{{stage=\"{stage}\"}} {}",
                lat.count
            );
        }

        out
    }
}

struct StageHistograms {
    embed: Histogram<u64>,
    cache: Histogram<u64>,
    retrieve: Histogram<u64>,
    rerank: Histogram<u64>,
    generate: Histogram<u64>,
    total: Histogram<u64>,
    ttft: Histogram<u64>,
    cost_saved_usd: f64,
}

impl StageHistograms {
    fn new() -> Self {
        let mk = || Histogram::<u64>::new_with_bounds(1, 60_000_000, 3).expect("valid hdr bounds");
        Self {
            embed: mk(),
            cache: mk(),
            retrieve: mk(),
            rerank: mk(),
            generate: mk(),
            total: mk(),
            ttft: mk(),
            cost_saved_usd: 0.0,
        }
    }
}

/// Thread-safe in-memory gateway telemetry registry backed by HDR Histograms.
pub struct MetricsRegistry {
    total_requests: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    rate_limited: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    tokens_saved: AtomicU64,
    adaptive_rerank_triggered: AtomicU64,
    adaptive_rerank_skipped: AtomicU64,
    cache_circuit_bypasses: AtomicU64,
    histograms: Mutex<StageHistograms>,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self {
            total_requests: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            rate_limited: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            tokens_saved: AtomicU64::new(0),
            adaptive_rerank_triggered: AtomicU64::new(0),
            adaptive_rerank_skipped: AtomicU64::new(0),
            cache_circuit_bypasses: AtomicU64::new(0),
            histograms: Mutex::new(StageHistograms::new()),
        }
    }

    pub fn record_rate_limited(&self) {
        self.rate_limited.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_adaptive_decision(&self, triggered: bool) {
        if triggered {
            self.adaptive_rerank_triggered
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.adaptive_rerank_skipped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_cache_circuit_bypass(&self) {
        self.cache_circuit_bypasses.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_query(
        &self,
        cache_hit: bool,
        latencies: &StageLatenciesMs,
        usage: &TokenUsage,
        saved_tokens: u64,
        saved_cost_usd: f64,
    ) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        if cache_hit {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            self.tokens_saved.fetch_add(saved_tokens, Ordering::Relaxed);
        } else {
            self.cache_misses.fetch_add(1, Ordering::Relaxed);
            self.prompt_tokens
                .fetch_add(u64::from(usage.prompt_tokens), Ordering::Relaxed);
            self.completion_tokens
                .fetch_add(u64::from(usage.completion_tokens), Ordering::Relaxed);
        }

        let mut h = self.histograms.lock().expect("metrics mutex poisoned");
        if cache_hit {
            h.cost_saved_usd += saved_cost_usd;
        }
        record_ms(&mut h.embed, latencies.embed_ms);
        record_ms(&mut h.cache, latencies.cache_ms);
        record_ms(&mut h.retrieve, latencies.retrieve_ms);
        record_ms(&mut h.rerank, latencies.rerank_ms);
        record_ms(&mut h.generate, latencies.generate_ms);
        record_ms(&mut h.total, latencies.total_ms);
        record_ms(&mut h.ttft, latencies.ttft_ms);
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let total_requests = self.total_requests.load(Ordering::Relaxed);
        let cache_hits = self.cache_hits.load(Ordering::Relaxed);
        let cache_misses = self.cache_misses.load(Ordering::Relaxed);
        let denom = cache_hits + cache_misses;
        let cache_hit_rate = if denom == 0 {
            0.0
        } else {
            cache_hits as f64 / denom as f64
        };

        let h = self.histograms.lock().expect("metrics mutex poisoned");
        MetricsSnapshot {
            total_requests,
            cache_hits,
            cache_misses,
            cache_hit_rate,
            rate_limited_requests: self.rate_limited.load(Ordering::Relaxed),
            total_prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            total_completion_tokens: self.completion_tokens.load(Ordering::Relaxed),
            estimated_tokens_saved: self.tokens_saved.load(Ordering::Relaxed),
            estimated_cost_saved_usd: h.cost_saved_usd,
            embed_latency: snap_hist(&h.embed),
            cache_latency: snap_hist(&h.cache),
            retrieve_latency: snap_hist(&h.retrieve),
            rerank_latency: snap_hist(&h.rerank),
            generate_latency: snap_hist(&h.generate),
            total_latency: snap_hist(&h.total),
            ttft_latency: snap_hist(&h.ttft),
            adaptive_rerank_triggered: self.adaptive_rerank_triggered.load(Ordering::Relaxed),
            adaptive_rerank_skipped: self.adaptive_rerank_skipped.load(Ordering::Relaxed),
            cache_circuit_bypasses: self.cache_circuit_bypasses.load(Ordering::Relaxed),
            cache_circuit_state: "closed".to_string(),
        }
    }
}

fn record_ms(hist: &mut Histogram<u64>, ms: f64) {
    if ms <= 0.0 {
        return;
    }
    let micros = (ms * 1000.0).round() as u64;
    let clamped = micros.clamp(1, 60_000_000);
    let _ = hist.record(clamped);
}

fn snap_hist(hist: &Histogram<u64>) -> LatencySnapshot {
    if hist.is_empty() {
        return LatencySnapshot::default();
    }
    LatencySnapshot {
        p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
        p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
        p99_ms: hist.value_at_quantile(0.99) as f64 / 1000.0,
        count: hist.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metrics_registry_percentiles_and_hit_rate() {
        let reg = MetricsRegistry::new();
        reg.record_query(
            false,
            &StageLatenciesMs {
                embed_ms: 4.0,
                cache_ms: 1.5,
                retrieve_ms: 8.0,
                rerank_ms: 12.0,
                generate_ms: 120.0,
                total_ms: 145.5,
                ttft_ms: 28.0,
            },
            &TokenUsage {
                prompt_tokens: 400,
                completion_tokens: 80,
                estimated_cost_usd: 0.000108,
            },
            0,
            0.0,
        );
        reg.record_query(
            true,
            &StageLatenciesMs {
                embed_ms: 3.5,
                cache_ms: 1.2,
                total_ms: 4.7,
                ..Default::default()
            },
            &TokenUsage::default(),
            480,
            0.000108,
        );

        let snap = reg.snapshot();
        assert_eq!(snap.total_requests, 2);
        assert_eq!(snap.cache_hits, 1);
        assert!((snap.cache_hit_rate - 0.5).abs() < 1e-9);
        assert_eq!(snap.estimated_tokens_saved, 480);
        assert!(snap.total_latency.p95_ms >= 140.0);

        let prom = snap.to_prometheus_text();
        assert!(prom.contains("rag_gateway_requests_total 2"));
        assert!(prom.contains("rag_gateway_cache_hits_total 1"));
        assert!(prom.contains("rag_gateway_tokens_total{type=\"saved\"} 480"));
        assert!(prom.contains("rag_gateway_cache_circuit_state{state=\"closed\"} 1"));
        assert!(prom.contains("rag_gateway_stage_latency_ms{stage=\"total\",quantile=\"0.95\"}"));
    }
}
