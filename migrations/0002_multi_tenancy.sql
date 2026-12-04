-- Multi-tenant isolation migration for rag-gateway
-- Safe and idempotent on both fresh and existing databases.

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';

ALTER TABLE query_logs
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';

ALTER TABLE audit_results
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';

-- Upgrade primary/foreign keys from (doc_id)/(id) to (tenant_id, doc_id)/(tenant_id, id)
-- so distinct tenants can safely ingest documents with identical doc_ids.
DO $$
DECLARE
    doc_pk_cols INTEGER;
    chunk_pk_cols INTEGER;
BEGIN
    SELECT array_length(conkey, 1) INTO doc_pk_cols
    FROM pg_constraint
    WHERE conrelid = 'documents'::regclass AND contype = 'p';

    IF doc_pk_cols = 1 THEN
        ALTER TABLE chunks DROP CONSTRAINT IF EXISTS chunks_doc_id_fkey;
        ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_pkey;
        ALTER TABLE documents ADD CONSTRAINT documents_pkey PRIMARY KEY (tenant_id, doc_id);
    END IF;

    SELECT array_length(conkey, 1) INTO chunk_pk_cols
    FROM pg_constraint
    WHERE conrelid = 'chunks'::regclass AND contype = 'p';

    IF chunk_pk_cols = 1 THEN
        ALTER TABLE chunks DROP CONSTRAINT IF EXISTS chunks_pkey;
        ALTER TABLE chunks ADD CONSTRAINT chunks_pkey PRIMARY KEY (tenant_id, id);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'chunks'::regclass AND conname = 'chunks_tenant_doc_fkey'
    ) THEN
        ALTER TABLE chunks
            ADD CONSTRAINT chunks_tenant_doc_fkey
            FOREIGN KEY (tenant_id, doc_id)
            REFERENCES documents(tenant_id, doc_id)
            ON DELETE CASCADE;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_id
    ON chunks (tenant_id);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc
    ON chunks (tenant_id, doc_id);

CREATE INDEX IF NOT EXISTS idx_query_logs_tenant_id
    ON query_logs (tenant_id);

CREATE INDEX IF NOT EXISTS idx_audit_results_tenant_id
    ON audit_results (tenant_id);
