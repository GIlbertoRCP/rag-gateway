use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheGuardRejection {
    NegationMismatch,
    AntonymConflict { incoming: String, cached: String },
    IdentifierMismatch { incoming: String, cached: String },
}

const NEGATION_TOKENS: &[&str] = &[
    "no", "not", "never", "none", "nor", "neither", "without", "cannot", "cant", "dont", "doesnt",
    "didnt", "isnt", "arent", "wasnt", "werent", "lack", "lacks", "lacking", "absent", "fail",
    "fails", "failed", "failing",
];

const ANTONYM_PAIRS: &[(&str, &str)] = &[
    ("higher", "lower"),
    ("high", "low"),
    ("more", "fewer"),
    ("more", "less"),
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("increased", "decreased"),
    ("increasing", "decreasing"),
    ("better", "poorer"),
    ("better", "worse"),
    ("good", "poor"),
    ("improve", "worsen"),
    ("improves", "worsens"),
    ("activate", "inhibit"),
    ("activates", "inhibits"),
    ("activation", "inhibition"),
    ("activated", "inhibited"),
    ("stimulate", "suppress"),
    ("stimulates", "suppresses"),
    ("promote", "prevent"),
    ("promotes", "prevents"),
    ("sensitivity", "resistance"),
    ("sensitive", "resistant"),
    ("positive", "negative"),
    ("elevated", "reduced"),
    ("upregulate", "downregulate"),
    ("upregulates", "downregulates"),
    ("gain", "loss"),
    ("agonist", "antagonist"),
    ("benign", "malignant"),
    ("always", "never"),
];

/// Fast (<20us) lexical safety guard executed on top of vector cosine similarity before serving
/// a semantic cache hit. Prevents high-cosine bi-encoder false-positive collisions caused by
/// negations ("is predictive" vs "is not predictive"), clinical antonyms ("better" vs "poorer"),
/// or mismatched numeric/gene identifiers ("BRCA1" vs "BRCA2", "1000" vs "2000").
pub fn check_semantic_cache_safety(
    incoming_query: &str,
    cached_query: &str,
) -> Result<(), CacheGuardRejection> {
    let inc_tokens = tokenize(incoming_query);
    let cac_tokens = tokenize(cached_query);

    // 1. Negation parity check.
    let inc_neg = count_negations(&inc_tokens);
    let cac_neg = count_negations(&cac_tokens);
    if (inc_neg % 2) != (cac_neg % 2) {
        return Err(CacheGuardRejection::NegationMismatch);
    }

    let inc_set: HashSet<&str> = inc_tokens.iter().map(String::as_str).collect();
    let cac_set: HashSet<&str> = cac_tokens.iter().map(String::as_str).collect();

    // 2. Mutually exclusive directional/clinical antonym check.
    for &(a, b) in ANTONYM_PAIRS {
        let inc_a = inc_set.contains(a);
        let inc_b = inc_set.contains(b);
        let cac_a = cac_set.contains(a);
        let cac_b = cac_set.contains(b);

        if inc_a && !inc_b && cac_b && !cac_a {
            return Err(CacheGuardRejection::AntonymConflict {
                incoming: a.to_string(),
                cached: b.to_string(),
            });
        }
        if inc_b && !inc_a && cac_a && !cac_b {
            return Err(CacheGuardRejection::AntonymConflict {
                incoming: b.to_string(),
                cached: a.to_string(),
            });
        }
    }

    // 3. Explicit numeric / alphanumeric gene-identifier mismatch check (e.g. BRCA1 vs BRCA2, 1000 vs 2000).
    let inc_ids = extract_specific_identifiers(&inc_tokens);
    let cac_ids = extract_specific_identifiers(&cac_tokens);
    if !inc_ids.is_empty() && !cac_ids.is_empty() && inc_ids != cac_ids {
        let inc_only = inc_ids.difference(&cac_ids).next().cloned();
        let cac_only = cac_ids.difference(&inc_ids).next().cloned();
        if let (Some(i), Some(c)) = (inc_only, cac_only) {
            return Err(CacheGuardRejection::IdentifierMismatch {
                incoming: i,
                cached: c,
            });
        }
    }

    Ok(())
}

fn tokenize(text: &str) -> Vec<String> {
    text.replace('\'', "")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

fn count_negations(tokens: &[String]) -> usize {
    tokens
        .iter()
        .filter(|t| NEGATION_TOKENS.contains(&t.as_str()))
        .count()
}

fn extract_specific_identifiers(tokens: &[String]) -> HashSet<String> {
    tokens
        .iter()
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_allows_true_paraphrase() {
        let q1 = "Does vitamin D deficiency increase the risk of developing multiple sclerosis?";
        let q2 = "Is low vitamin D associated with a higher likelihood of multiple sclerosis?";
        assert_eq!(check_semantic_cache_safety(q1, q2), Ok(()));
    }

    #[test]
    fn test_rejects_negation_flip() {
        let q1 = "CRP is predictive of postoperative mortality following CABG.";
        let q2 = "CRP is not predictive of postoperative mortality following CABG.";
        assert_eq!(
            check_semantic_cache_safety(q1, q2),
            Err(CacheGuardRejection::NegationMismatch)
        );
    }

    #[test]
    fn test_rejects_clinical_antonym() {
        let q1 = "ALDH1 expression is associated with better breast cancer outcomes.";
        let q2 = "ALDH1 expression is associated with poorer prognosis in breast cancer.";
        assert!(matches!(
            check_semantic_cache_safety(q1, q2),
            Err(CacheGuardRejection::AntonymConflict { .. })
        ));
    }

    #[test]
    fn test_rejects_gene_identifier_swap() {
        let q1 = "BRCA1 mutations increase sensitivity to PARP inhibitors.";
        let q2 = "BRCA2 mutations increase sensitivity to PARP inhibitors.";
        assert!(matches!(
            check_semantic_cache_safety(q1, q2),
            Err(CacheGuardRejection::IdentifierMismatch { .. })
        ));
    }
}
