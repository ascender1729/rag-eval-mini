//! Per-query ranking metrics. Relevance grades follow trec_eval / pytrec_eval:
//! a document counts as relevant when its grade is > 0, and nDCG uses linear gain.

use std::collections::{HashMap, HashSet};

pub type Qrels = HashMap<String, i64>;

fn relevant_count(qrels: &Qrels) -> usize {
    qrels.values().filter(|&&g| g > 0).count()
}

/// Ranked lists can contain duplicates after chunk-to-doc mapping bugs; count each doc once.
fn dedup_top_k(ranked: &[String], k: usize) -> Vec<&String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for d in ranked {
        if out.len() == k {
            break;
        }
        if seen.insert(d) {
            out.push(d);
        }
    }
    out
}

/// Share of the relevant documents that appear in the top k. None when the query has no relevant docs.
pub fn recall_at_k(ranked: &[String], qrels: &Qrels, k: usize) -> Option<f64> {
    let n_rel = relevant_count(qrels);
    if n_rel == 0 {
        return None;
    }
    let hits = dedup_top_k(ranked, k)
        .iter()
        .filter(|d| qrels.get(d.as_str()).copied().unwrap_or(0) > 0)
        .count();
    Some(hits as f64 / n_rel as f64)
}

/// 1 when at least one relevant doc is in the top k, else 0. Used with the Wilson interval.
pub fn hit_at_k(ranked: &[String], qrels: &Qrels, k: usize) -> Option<bool> {
    if relevant_count(qrels) == 0 {
        return None;
    }
    Some(
        dedup_top_k(ranked, k)
            .iter()
            .any(|d| qrels.get(d.as_str()).copied().unwrap_or(0) > 0),
    )
}

/// Reciprocal rank of the first relevant doc within the top k (0 if none).
pub fn mrr_at_k(ranked: &[String], qrels: &Qrels, k: usize) -> Option<f64> {
    if relevant_count(qrels) == 0 {
        return None;
    }
    for (i, d) in dedup_top_k(ranked, k).iter().enumerate() {
        if qrels.get(d.as_str()).copied().unwrap_or(0) > 0 {
            return Some(1.0 / (i as f64 + 1.0));
        }
    }
    Some(0.0)
}

/// nDCG@k with linear gain and log2(rank + 1) discount, the pytrec_eval definition BEIR reports.
pub fn ndcg_at_k(ranked: &[String], qrels: &Qrels, k: usize) -> Option<f64> {
    if relevant_count(qrels) == 0 {
        return None;
    }
    let dcg: f64 = dedup_top_k(ranked, k)
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let g = qrels.get(d.as_str()).copied().unwrap_or(0).max(0) as f64;
            g / (i as f64 + 2.0).log2()
        })
        .sum();
    let mut grades: Vec<i64> = qrels.values().copied().filter(|&g| g > 0).collect();
    grades.sort_unstable_by(|a, b| b.cmp(a));
    let idcg: f64 = grades
        .iter()
        .take(k)
        .enumerate()
        .map(|(i, &g)| g as f64 / (i as f64 + 2.0).log2())
        .sum();
    Some(dcg / idcg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|x| x.to_string()).collect()
    }
    fn q(xs: &[(&str, i64)]) -> Qrels {
        xs.iter().map(|(d, g)| (d.to_string(), *g)).collect()
    }
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn recall_counts_relevant_in_top_k() {
        let r = s(&["a", "x", "b", "y"]);
        let qr = q(&[("a", 1), ("b", 1), ("c", 1)]);
        assert!(close(recall_at_k(&r, &qr, 1).unwrap(), 1.0 / 3.0));
        assert!(close(recall_at_k(&r, &qr, 3).unwrap(), 2.0 / 3.0));
        assert!(close(recall_at_k(&r, &qr, 100).unwrap(), 2.0 / 3.0));
    }

    #[test]
    fn zero_grade_is_not_relevant() {
        let qr = q(&[("a", 0), ("b", 1)]);
        assert!(close(recall_at_k(&s(&["a"]), &qr, 1).unwrap(), 0.0));
        assert_eq!(hit_at_k(&s(&["a"]), &qr, 1), Some(false));
    }

    #[test]
    fn no_relevant_docs_gives_none() {
        let qr = q(&[("a", 0)]);
        assert_eq!(recall_at_k(&s(&["a"]), &qr, 1), None);
        assert_eq!(mrr_at_k(&s(&["a"]), &qr, 1), None);
        assert_eq!(ndcg_at_k(&s(&["a"]), &qr, 1), None);
        assert_eq!(hit_at_k(&s(&["a"]), &qr, 1), None);
    }

    #[test]
    fn mrr_uses_first_relevant_rank() {
        let qr = q(&[("b", 1), ("c", 1)]);
        assert!(close(mrr_at_k(&s(&["a", "b", "c"]), &qr, 10).unwrap(), 0.5));
        assert!(close(mrr_at_k(&s(&["a", "b"]), &qr, 1).unwrap(), 0.0));
    }

    #[test]
    fn ndcg_hand_computed() {
        // ranked: a(rel 1), x(0), b(rel 1); 2 relevant total.
        // DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5 ; IDCG = 1 + 1/log2(3)
        let qr = q(&[("a", 1), ("b", 1)]);
        let want = 1.5 / (1.0 + 1.0 / 3f64.log2());
        assert!(close(ndcg_at_k(&s(&["a", "x", "b"]), &qr, 10).unwrap(), want));
        assert!(close(ndcg_at_k(&s(&["a", "b"]), &qr, 10).unwrap(), 1.0));
    }

    #[test]
    fn ndcg_graded_and_truncated_ideal() {
        // grades 2 and 1, k = 1: ideal is the grade-2 doc at rank 1.
        let qr = q(&[("a", 1), ("b", 2)]);
        assert!(close(ndcg_at_k(&s(&["a"]), &qr, 1).unwrap(), 0.5));
        assert!(close(ndcg_at_k(&s(&["b"]), &qr, 1).unwrap(), 1.0));
    }

    #[test]
    fn duplicates_count_once() {
        let qr = q(&[("a", 1), ("b", 1)]);
        let r = s(&["a", "a", "b"]);
        assert!(close(recall_at_k(&r, &qr, 2).unwrap(), 1.0));
        assert!(close(ndcg_at_k(&r, &qr, 2).unwrap(), 1.0));
    }
}
