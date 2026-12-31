"""rag-eval-mini: a small retrieval evaluation harness with a Rust metrics core."""

from rag_eval_mini._core import (
    Bm25,
    bootstrap_mean,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    tokenize,
    wilson,
)

__all__ = [
    "Bm25",
    "bootstrap_mean",
    "hit_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "paired_bootstrap",
    "recall_at_k",
    "tokenize",
    "wilson",
]
__version__ = "0.1.0"
