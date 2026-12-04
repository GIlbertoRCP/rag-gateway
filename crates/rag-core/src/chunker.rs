#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextChunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub chunk_index: u32,
    pub content: String,
    pub char_start: u32,
    pub char_end: u32,
}

/// Splits a document into character-bounded overlapping chunks while respecting word boundaries.
pub fn chunk_document(
    doc_id: &str,
    content: &str,
    chunk_size: usize,
    chunk_overlap: usize,
) -> Vec<TextChunk> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let size = chunk_size.max(64);
    let overlap = chunk_overlap.min(size / 2);
    let chars: Vec<(usize, char)> = trimmed.char_indices().collect();
    let total_chars = chars.len();

    let mut chunks = Vec::new();
    let mut start_idx = 0usize;
    let mut chunk_index = 0u32;

    while start_idx < total_chars {
        let mut end_idx = (start_idx + size).min(total_chars);

        // Snap end boundary backward to nearest whitespace if we aren't at the end.
        if end_idx < total_chars {
            let min_boundary = start_idx + (size / 2);
            let mut candidate = end_idx;
            while candidate > min_boundary && !chars[candidate - 1].1.is_whitespace() {
                candidate -= 1;
            }
            if candidate > min_boundary {
                end_idx = candidate;
            }
        }

        let byte_start = chars[start_idx].0;
        let byte_end = if end_idx < total_chars {
            chars[end_idx].0
        } else {
            trimmed.len()
        };

        let slice = trimmed[byte_start..byte_end].trim();
        if !slice.is_empty() {
            chunks.push(TextChunk {
                chunk_id: format!("{doc_id}#c{chunk_index}"),
                doc_id: doc_id.to_string(),
                chunk_index,
                content: slice.to_string(),
                char_start: start_idx as u32,
                char_end: end_idx as u32,
            });
            chunk_index += 1;
        }

        if end_idx >= total_chars {
            break;
        }

        let step = end_idx
            .saturating_sub(start_idx)
            .saturating_sub(overlap)
            .max(1);
        start_idx += step;
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunking_preserves_spans_and_overlap() {
        let text = "PostgreSQL with pgvector enables HNSW approximate nearest neighbor search. \
                    Combining dense vector similarity with tsvector BM25 keyword search via \
                    Reciprocal Rank Fusion improves recall on mixed terminology queries.";
        let chunks = chunk_document("doc-1", text, 90, 20);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].chunk_id, "doc-1#c0");
        assert_eq!(chunks[0].char_start, 0);
        assert!(chunks[1].char_start < chunks[0].char_end);
    }

    #[test]
    fn test_empty_document_returns_empty() {
        assert!(chunk_document("empty", "   \n  ", 200, 40).is_empty());
    }
}
