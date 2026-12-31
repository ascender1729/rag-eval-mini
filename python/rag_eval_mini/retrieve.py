"""Retrievers over chunk texts. Each returns, per query, chunk hits sorted by score."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence

from rag_eval_mini import _core

# Short English stopword list (Lucene's default English set) so BM25 is not dominated by
# function words; stemming uses the Snowball English stemmer from PyStemmer.
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their "
    "then there these they this to was will with".split()
)


class Analyzer:
    def __init__(self, stem: bool = True):
        self._stemmer = None
        if stem:
            import Stemmer

            self._stemmer = Stemmer.Stemmer("english")

    def __call__(self, text: str) -> list[str]:
        toks = [t for t in _core.tokenize(text) if t not in STOPWORDS]
        return self._stemmer.stemWords(toks) if self._stemmer else toks


class Bm25Retriever:
    name = "bm25"

    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75, stem: bool = True):
        self.analyze = Analyzer(stem)
        self.index = _core.Bm25([self.analyze(t) for t in texts], k1, b)

    def search(self, queries: Sequence[str], k: int) -> list[list[tuple[int, float]]]:
        return self.index.search_batch([self.analyze(q) for q in queries], k)


class DenseRetriever:
    """Exact inner-product search (faiss IndexFlatIP) over L2-normalised embeddings = cosine."""

    name = "dense"

    def __init__(self, texts: Sequence[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 batch_size: int = 64, encoder=None, cache_dir: str | None = None):
        import faiss
        import numpy as np

        if encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(model_name, device="cpu")
        self.encoder = encoder
        self.batch_size = batch_size
        emb = None
        cache_fp = None
        if cache_dir:
            # Document embeddings are deterministic for a fixed model and text list; caching them
            # makes reruns (for example a new metric) cost seconds instead of CPU-minutes.
            h = hashlib.sha1(model_name.encode() + b"\0" + "\0".join(texts).encode("utf-8")).hexdigest()
            cache_fp = os.path.join(cache_dir, f"{h}.npy")
            if os.path.exists(cache_fp):
                emb = np.load(cache_fp)
        if emb is None:
            emb = np.asarray(self._encode(texts), dtype="float32")
            if cache_fp:
                os.makedirs(cache_dir, exist_ok=True)
                np.save(cache_fp, emb)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def _encode(self, texts: Sequence[str]):
        return self.encoder.encode(list(texts), batch_size=self.batch_size,
                                   normalize_embeddings=True, show_progress_bar=False)

    def search(self, queries: Sequence[str], k: int) -> list[list[tuple[int, float]]]:
        import numpy as np

        q = np.asarray(self._encode(queries), dtype="float32")
        k = min(k, self.index.ntotal)
        scores, idx = self.index.search(q, k)
        return [[(int(i), float(s)) for i, s in zip(ri, rs) if i >= 0] for ri, rs in zip(idx, scores)]
