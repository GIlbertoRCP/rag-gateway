use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;

use crate::types::{Citation, RetrievedChunk};

#[derive(Debug, Clone)]
pub struct GroundingReport {
    pub citations: Vec<Citation>,
    pub invalid_citations: Vec<String>,
    pub grounding_score: f64,
}

fn citation_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[([A-Za-z0-9_.:#-]+)\]").expect("valid citation regex"))
}

/// Extracts `[chunk_id]` markers from an answer, resolves them to exact retrieved chunk spans,
/// rejects hallucinated chunk IDs, and computes a sentence-level grounding score in [0.0, 1.0].
pub fn verify_citations(answer: &str, retrieved: &[RetrievedChunk]) -> GroundingReport {
    let chunk_map: HashMap<&str, &RetrievedChunk> =
        retrieved.iter().map(|c| (c.chunk_id.as_str(), c)).collect();

    let mut seen_valid = HashSet::new();
    let mut seen_invalid = HashSet::new();
    let mut citations = Vec::new();
    let mut invalid_citations = Vec::new();

    for cap in citation_regex().captures_iter(answer) {
        let id = cap[1].trim();
        if let Some(chunk) = chunk_map.get(id) {
            if seen_valid.insert(id.to_string()) {
                let snippet: String = chunk.content.chars().take(160).collect();
                citations.push(Citation {
                    chunk_id: chunk.chunk_id.clone(),
                    doc_id: chunk.doc_id.clone(),
                    doc_title: chunk.doc_title.clone(),
                    char_start: chunk.char_start,
                    char_end: chunk.char_end,
                    snippet,
                });
            }
        } else if seen_invalid.insert(id.to_string()) {
            invalid_citations.push(id.to_string());
        }
    }

    let sentences: Vec<&str> = answer
        .split(['.', '!', '?', '\n'])
        .map(str::trim)
        .filter(|s| s.split_whitespace().count() >= 4)
        .collect();

    let grounding_score = if sentences.is_empty() {
        if citations.is_empty() {
            0.0
        } else {
            1.0
        }
    } else {
        let supported = sentences
            .iter()
            .filter(|sentence| {
                citation_regex()
                    .captures_iter(sentence)
                    .any(|cap| chunk_map.contains_key(cap[1].trim()))
            })
            .count();
        let raw_ratio = supported as f64 / sentences.len() as f64;
        let penalty = (invalid_citations.len() as f64 * 0.15).min(0.5);
        (raw_ratio - penalty).clamp(0.0, 1.0)
    };

    GroundingReport {
        citations,
        invalid_citations,
        grounding_score,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_chunk(id: &str) -> RetrievedChunk {
        RetrievedChunk {
            chunk_id: id.to_string(),
            doc_id: "doc1".to_string(),
            doc_title: "Hybrid Search".to_string(),
            chunk_index: 0,
            content: "Reciprocal Rank Fusion combines sparse BM25 and dense HNSW rankings."
                .to_string(),
            char_start: 0,
            char_end: 68,
            score: 0.9,
            bm25_score: 0.8,
            dense_score: 0.92,
            rerank_score: 0.0,
        }
    }

    #[test]
    fn test_valid_and_invalid_citations() {
        let chunks = vec![sample_chunk("doc1#c0")];
        let answer = "RRF fuses sparse and dense rankings [doc1#c0]. \
                      Another claim references a phantom source [doc99#c4].";
        let report = verify_citations(answer, &chunks);
        assert_eq!(report.citations.len(), 1);
        assert_eq!(report.citations[0].chunk_id, "doc1#c0");
        assert_eq!(report.invalid_citations, vec!["doc99#c4".to_string()]);
        assert!(report.grounding_score > 0.0 && report.grounding_score < 0.5);
    }

    #[test]
    fn test_fully_grounded_answer() {
        let chunks = vec![sample_chunk("doc1#c0")];
        let answer = "RRF merges sparse BM25 and dense vector rankings into one score [doc1#c0].";
        let report = verify_citations(answer, &chunks);
        assert_eq!(report.citations.len(), 1);
        assert!(report.invalid_citations.is_empty());
        assert!((report.grounding_score - 1.0).abs() < 1e-9);
    }
}
