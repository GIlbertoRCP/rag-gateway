#!/usr/bin/env bash
set -euo pipefail

# End-to-End Integration Test Suite for rag-gateway
# Verifies auth & anti-spoofing, multi-tenant SQL + Redis HNSW isolation,
# JSONB metadata filtering, HTTP/2 streaming, targeted cache invalidation,
# async faithfulness audits, GDPR purge, and Prometheus /metrics exposition.
#
# Expected API_KEYS on rag-gateway:
#   sk-acme-e2e:acme-e2e,sk-globex-e2e:globex-e2e,sk-admin-e2e:*

RAGCTL="${RAGCTL:-ragctl}"
ADDR="${RAG_GATEWAY_ADDR:-http://127.0.0.1:50051}"
METRICS_HOST="${METRICS_HOST:-127.0.0.1}"
METRICS_PORT="${METRICS_PORT:-9090}"

ACME_KEY="sk-acme-e2e"
GLOBEX_KEY="sk-globex-e2e"
ADMIN_KEY="sk-admin-e2e"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

pass() { printf "[PASS] %s\n" "$1"; }
fail() { printf "[FAIL] %s\n" "$1" >&2; exit 1; }

assert_contains() {
  local haystack="$1" needle="$2" label="$3"
  if ! grep -Fq -- "$needle" <<<"$haystack"; then
    echo "--- OUTPUT ---" >&2
    echo "$haystack" >&2
    fail "$label (expected to contain: '$needle')"
  fi
}

assert_not_contains() {
  local haystack="$1" needle="$2" label="$3"
  if grep -Fq -- "$needle" <<<"$haystack"; then
    echo "--- OUTPUT ---" >&2
    echo "$haystack" >&2
    fail "$label (expected NOT to contain: '$needle')"
  fi
}

assert_fails_with() {
  local expected="$1" label="$2"
  shift 2
  set +e
  local out
  out="$("$@" 2>&1)"
  local rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    echo "--- OUTPUT ---" >&2
    echo "$out" >&2
    fail "$label (expected non-zero exit, got 0)"
  fi
  assert_contains "$out" "$expected" "$label"
}

echo "=== Running rag-gateway E2E Integration Suite ($ADDR) ==="

# 1. Health check must remain open for readiness probes
out="$("$RAGCTL" --addr "$ADDR" health)"
assert_contains "$out" "healthy     : true" "HealthCheck open"
pass "1. HealthCheck open & healthy"

# 2. Unauthenticated & invalid API key rejections
assert_fails_with "Unauthenticated" "Missing API key rejected" \
  "$RAGCTL" --addr "$ADDR" query "test"
assert_fails_with "Unauthenticated" "Wrong API key rejected" \
  "$RAGCTL" --addr "$ADDR" --api-key "sk-wrong-key" query "test"
pass "2. Unauthenticated and invalid API keys rejected"

# 3. Cross-tenant spoofing blocked
assert_fails_with "PermissionDenied" "Tenant spoofing blocked" \
  "$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" query "test" --tenant "globex-e2e"
pass "3. Cross-tenant spoofing blocked with PermissionDenied"

# 4. Ingest identical doc_id='policy-1' + metadata into acme-e2e and globex-e2e
cat >"$TMP_DIR/acme.jsonl" <<'EOF'
{"doc_id":"policy-1","title":"Acme Q4 Plan","content":"Acme Corp Q4 cloud budget is 12 million USD and Project Phoenix launches in Berlin.","metadata":{"department":"engineering","year":"2025"}}
{"doc_id":"policy-2","title":"Acme Legal Policy","content":"Acme Legal compliance requires 30-day data retention audits for all enterprise contracts.","metadata":{"department":"legal","year":"2024"}}
EOF

cat >"$TMP_DIR/globex.jsonl" <<'EOF'
{"doc_id":"policy-1","title":"Globex Q4 Plan","content":"Globex Inc Q4 cloud budget is 45 million USD and Project Titan launches in Tokyo.","metadata":{"department":"engineering","year":"2025"}}
EOF

out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" ingest -f "$TMP_DIR/acme.jsonl")"
assert_contains "$out" "Ingested 2 documents" "Ingest acme-e2e"
out="$("$RAGCTL" --addr "$ADDR" --api-key "$GLOBEX_KEY" ingest -f "$TMP_DIR/globex.jsonl")"
assert_contains "$out" "Ingested 1 documents" "Ingest globex-e2e"
pass "4. Multi-tenant ingest with identical doc_id='policy-1' and JSONB metadata"

# 5. Cross-tenant retrieval + Redis HNSW semantic cache isolation
QUERY="What is the Q4 cloud budget and where does the project launch?"
out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" query "$QUERY" --mode hybrid_rrf)"
assert_contains "$out" "Cache        : MISS" "acme cold miss"
assert_contains "$out" "Berlin" "acme retrieves Berlin"
assert_not_contains "$out" "Tokyo" "acme never sees Tokyo"

out="$("$RAGCTL" --addr "$ADDR" --api-key "$GLOBEX_KEY" query "$QUERY" --mode hybrid_rrf)"
assert_contains "$out" "Cache        : MISS" "globex cold miss (no cross-tenant cache leak)"
assert_contains "$out" "Tokyo" "globex retrieves Tokyo"
assert_not_contains "$out" "Berlin" "globex never sees Berlin"

out="$("$RAGCTL" --addr "$ADDR" --api-key "$GLOBEX_KEY" query "$QUERY" --mode hybrid_rrf)"
assert_contains "$out" "Cache        : HIT" "globex warm cache hit"
assert_contains "$out" "Tokyo" "globex cached Tokyo"

out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" query "$QUERY" --mode hybrid_rrf)"
assert_contains "$out" "Cache        : HIT" "acme warm cache hit"
assert_contains "$out" "Berlin" "acme cached Berlin"
pass "5. Cross-tenant retrieval & Redis HNSW semantic cache isolation verified"

# 6. Structured JSONB metadata filtering
out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" query "What are the compliance and launch policies?" --mode dense --filter department=legal)"
assert_contains "$out" "30-day data retention" "metadata filter department=legal"
assert_not_contains "$out" "Berlin" "metadata filter excludes engineering doc"

out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" query "What are the compliance policies?" --mode bm25 --filter department=finance)"
assert_contains "$out" "Insufficient evidence" "metadata filter non-matching department"
pass "6. GIN-indexed JSONB metadata filtering verified"

# 7. HTTP/2 Server-Streaming QueryStream RPC
out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" query "$QUERY" --mode hybrid_adaptive --stream)"
assert_contains "$out" "Answer (streamed):" "QueryStream emitted deltas"
assert_contains "$out" "ttft=" "QueryStream reported TTFT"
pass "7. HTTP/2 server-streaming QueryStream + TTFT verified"

# 8. DeleteDocument + targeted tenant cache invalidation (zero collateral eviction)
out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" delete-doc policy-1)"
assert_contains "$out" "deleted=true" "DeleteDocument succeeded"

out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" query "$QUERY" --mode hybrid_rrf)"
assert_contains "$out" "Cache        : MISS" "acme cache invalidated after delete"
assert_not_contains "$out" "Berlin" "deleted doc no longer served"

out="$("$RAGCTL" --addr "$ADDR" --api-key "$GLOBEX_KEY" query "$QUERY" --mode hybrid_rrf)"
assert_contains "$out" "Cache        : HIT" "globex cache unaffected by acme deletion"
assert_contains "$out" "Tokyo" "globex still serves Tokyo from warm cache"
pass "8. DeleteDocument & tenant-scoped cache invalidation (zero collateral eviction)"

# 9. Async faithfulness audits + Prometheus /metrics scrape + GDPR purge
sleep 2
out="$("$RAGCTL" --addr "$ADDR" --api-key "$ACME_KEY" audits)"
assert_contains "$out" "tenant='acme-e2e'" "GetAuditSummary scoped to acme-e2e"
assert_not_contains "$out" "Total Audited Samples  : 0" "rag-worker persisted acme-e2e audits"

# Scrape Prometheus /metrics (uses curl if available, else pure bash /dev/tcp)
if command -v curl >/dev/null 2>&1; then
  metrics_out="$(curl -fsS "http://${METRICS_HOST}:${METRICS_PORT}/metrics")"
else
  exec 3<>"/dev/tcp/${METRICS_HOST}/${METRICS_PORT}"
  printf "GET /metrics HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n" "$METRICS_HOST" >&3
  metrics_out="$(cat <&3 2>/dev/null || true)"
  exec 3>&-
fi
assert_contains "$metrics_out" "rag_gateway_requests_total" "Prometheus requests counter"
assert_contains "$metrics_out" "rag_gateway_cache_hit_rate" "Prometheus cache hit rate"
assert_contains "$metrics_out" 'rag_gateway_cache_circuit_state{state="closed"} 1' "Prometheus circuit breaker state"

out="$("$RAGCTL" --addr "$ADDR" --api-key "$ADMIN_KEY" purge-tenant --tenant acme-e2e --yes)"
assert_contains "$out" "PurgeTenant(tenant='acme-e2e')" "GDPR purge acme-e2e"
out="$("$RAGCTL" --addr "$ADDR" --api-key "$ADMIN_KEY" purge-tenant --tenant globex-e2e --yes)"
assert_contains "$out" "PurgeTenant(tenant='globex-e2e')" "GDPR purge globex-e2e"
pass "9. Async audits, Prometheus /metrics scrape, and GDPR tenant purge verified"

echo "=== ALL 9 E2E INTEGRATION CHECKS PASSED ==="
