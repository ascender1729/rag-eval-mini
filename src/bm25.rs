//! Okapi BM25 over pre-tokenised documents, with a Lucene-style idf
//! ln(1 + (N - df + 0.5) / (df + 0.5)), which stays positive for very common terms.

use std::collections::HashMap;

pub struct Bm25 {
    k1: f64,
    b: f64,
    doc_len: Vec<f64>,
    avgdl: f64,
    /// term -> postings (doc index, term frequency)
    postings: HashMap<String, Vec<(u32, u32)>>,
}

/// Lowercase and split on anything that is not alphanumeric. Stemming and stopwords are left
/// to the caller so the same tokens can be fed from Python.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect()
}

impl Bm25 {
    pub fn new(docs: &[Vec<String>], k1: f64, b: f64) -> Self {
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut doc_len = Vec::with_capacity(docs.len());
        for (i, toks) in docs.iter().enumerate() {
            doc_len.push(toks.len() as f64);
            let mut tf: HashMap<&str, u32> = HashMap::new();
            for t in toks {
                *tf.entry(t.as_str()).or_insert(0) += 1;
            }
            for (t, c) in tf {
                postings.entry(t.to_string()).or_default().push((i as u32, c));
            }
        }
        let avgdl = if docs.is_empty() {
            0.0
        } else {
            doc_len.iter().sum::<f64>() / docs.len() as f64
        };
        Bm25 { k1, b, doc_len, avgdl, postings }
    }

    pub fn n_docs(&self) -> usize {
        self.doc_len.len()
    }

    fn idf(&self, df: usize) -> f64 {
        let n = self.n_docs() as f64;
        (1.0 + (n - df as f64 + 0.5) / (df as f64 + 0.5)).ln()
    }

    /// Top-k (doc index, score), score descending, ties broken by lower index for determinism.
    /// Repeated query terms count once per occurrence, as in Lucene's BooleanQuery of term clauses.
    pub fn search(&self, query: &[String], k: usize) -> Vec<(usize, f64)> {
        let mut scores: HashMap<u32, f64> = HashMap::new();
        for t in query {
            if let Some(p) = self.postings.get(t) {
                let idf = self.idf(p.len());
                for &(d, tf) in p {
                    let tf = tf as f64;
                    let norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[d as usize] / self.avgdl);
                    *scores.entry(d).or_insert(0.0) += idf * tf * (self.k1 + 1.0) / (tf + norm);
                }
            }
        }
        let mut v: Vec<(usize, f64)> = scores.into_iter().map(|(d, s)| (d as usize, s)).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        v.truncate(k);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs() -> Vec<Vec<String>> {
        ["the cat sat on the mat", "dogs chase cats", "the quick brown fox", "cat cat cat"]
            .iter()
            .map(|d| tokenize(d))
            .collect()
    }

    #[test]
    fn tokenize_lowercases_and_splits() {
        assert_eq!(tokenize("Hello, World! COVID-19"), vec!["hello", "world", "covid", "19"]);
        assert!(tokenize("  ,.; ").is_empty());
    }

    #[test]
    fn ranks_by_term_frequency_with_saturation() {
        let idx = Bm25::new(&docs(), 1.2, 0.75);
        let r = idx.search(&tokenize("cat"), 10);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].0, 3); // "cat cat cat"
        assert_eq!(r[1].0, 0);
        assert!(r[0].1 > r[1].1);
    }

    #[test]
    fn hand_computed_score() {
        // doc 3 = "cat cat cat": tf 3, dl 3; avgdl = (6+3+4+3)/4 = 4; df(cat) = 2, N = 4.
        let idx = Bm25::new(&docs(), 1.2, 0.75);
        let idf = (1.0f64 + (4.0 - 2.0 + 0.5) / (2.0 + 0.5)).ln();
        let norm = 1.2 * (1.0 - 0.75 + 0.75 * 3.0 / 4.0);
        let want = idf * 3.0 * 2.2 / (3.0 + norm);
        let got = idx.search(&tokenize("cat"), 1)[0].1;
        assert!((got - want).abs() < 1e-12);
    }

    #[test]
    fn unknown_terms_and_truncation() {
        let idx = Bm25::new(&docs(), 1.2, 0.75);
        assert!(idx.search(&tokenize("zebra"), 5).is_empty());
        assert_eq!(idx.search(&tokenize("the cat"), 1).len(), 1);
        assert_eq!(idx.n_docs(), 4);
    }

    #[test]
    fn ties_break_by_index() {
        let d: Vec<Vec<String>> = vec![tokenize("a b"), tokenize("a b")];
        let idx = Bm25::new(&d, 1.2, 0.75);
        let r = idx.search(&tokenize("a"), 2);
        assert_eq!((r[0].0, r[1].0), (0, 1));
    }

    #[test]
    fn empty_index() {
        let idx = Bm25::new(&[], 1.2, 0.75);
        assert!(idx.search(&tokenize("a"), 3).is_empty());
    }
}
