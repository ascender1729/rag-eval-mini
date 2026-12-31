//! rag_eval_core: retrieval metrics, interval estimates and BM25.
//! The `python` feature adds PyO3 bindings exposed as `rag_eval_mini._core`.

pub mod bm25;
pub mod metrics;
pub mod stats;

#[cfg(feature = "python")]
mod py {
    use crate::{bm25, metrics, stats};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use std::collections::HashMap;

    #[pyfunction]
    fn recall_at_k(ranked: Vec<String>, qrels: HashMap<String, i64>, k: usize) -> Option<f64> {
        metrics::recall_at_k(&ranked, &qrels, k)
    }

    #[pyfunction]
    fn hit_at_k(ranked: Vec<String>, qrels: HashMap<String, i64>, k: usize) -> Option<bool> {
        metrics::hit_at_k(&ranked, &qrels, k)
    }

    #[pyfunction]
    fn mrr_at_k(ranked: Vec<String>, qrels: HashMap<String, i64>, k: usize) -> Option<f64> {
        metrics::mrr_at_k(&ranked, &qrels, k)
    }

    #[pyfunction]
    fn ndcg_at_k(ranked: Vec<String>, qrels: HashMap<String, i64>, k: usize) -> Option<f64> {
        metrics::ndcg_at_k(&ranked, &qrels, k)
    }

    #[pyfunction]
    #[pyo3(signature = (k, n, z = 1.96))]
    fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
        stats::wilson(k, n, z)
    }

    #[pyfunction]
    #[pyo3(signature = (xs, n_boot = 2000, alpha = 0.05, seed = 0))]
    fn bootstrap_mean(xs: Vec<f64>, n_boot: usize, alpha: f64, seed: u64) -> Option<(f64, f64, f64)> {
        stats::bootstrap_mean(&xs, n_boot, alpha, seed)
    }

    #[pyfunction]
    #[pyo3(signature = (a, b, n_boot = 2000, alpha = 0.05, seed = 0))]
    fn paired_bootstrap(
        a: Vec<f64>,
        b: Vec<f64>,
        n_boot: usize,
        alpha: f64,
        seed: u64,
    ) -> PyResult<Option<(f64, f64, f64)>> {
        stats::paired_bootstrap(&a, &b, n_boot, alpha, seed).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn tokenize(text: &str) -> Vec<String> {
        bm25::tokenize(text)
    }

    #[pyclass(name = "Bm25", frozen)]
    struct PyBm25(bm25::Bm25);

    #[pymethods]
    impl PyBm25 {
        #[new]
        #[pyo3(signature = (docs, k1 = 1.2, b = 0.75))]
        fn new(docs: Vec<Vec<String>>, k1: f64, b: f64) -> Self {
            PyBm25(bm25::Bm25::new(&docs, k1, b))
        }

        fn __len__(&self) -> usize {
            self.0.n_docs()
        }

        fn search(&self, query: Vec<String>, k: usize) -> Vec<(usize, f64)> {
            self.0.search(&query, k)
        }

        fn search_batch(&self, py: Python<'_>, queries: Vec<Vec<String>>, k: usize) -> Vec<Vec<(usize, f64)>> {
            py.allow_threads(|| queries.iter().map(|q| self.0.search(q, k)).collect())
        }
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(recall_at_k, m)?)?;
        m.add_function(wrap_pyfunction!(hit_at_k, m)?)?;
        m.add_function(wrap_pyfunction!(mrr_at_k, m)?)?;
        m.add_function(wrap_pyfunction!(ndcg_at_k, m)?)?;
        m.add_function(wrap_pyfunction!(wilson, m)?)?;
        m.add_function(wrap_pyfunction!(bootstrap_mean, m)?)?;
        m.add_function(wrap_pyfunction!(paired_bootstrap, m)?)?;
        m.add_function(wrap_pyfunction!(tokenize, m)?)?;
        m.add_class::<PyBm25>()?;
        Ok(())
    }
}
