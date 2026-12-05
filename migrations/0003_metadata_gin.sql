-- GIN jsonb_path_ops index for fast structured metadata containment (@>) filtering
CREATE INDEX IF NOT EXISTS idx_documents_metadata_gin
    ON documents USING gin (metadata jsonb_path_ops);
