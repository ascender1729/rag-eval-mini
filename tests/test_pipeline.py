"""Chunker, chunk-to-doc pooling, judge interface and a tiny synthetic end-to-end run."""

import json

import numpy as np
import pytest

from rag_eval_mini import run
from rag_eval_mini.chunking import chunk_corpus, chunk_words, max_pool
from rag_eval_mini.data import Dataset, read_qrels_tsv
from rag_eval_mini.judge import MockJudge, score_faithfulness
from rag_eval_mini.retrieve import Analyzer, Bm25Retriever


def test_chunk_words_windows_and_overlap():
    text = " ".join(str(i) for i in range(10))
    assert chunk_words(text, 4, 1) == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]
    assert chunk_words(text, 4, 0) == ["0 1 2 3", "4 5 6 7", "8 9"]
    assert chunk_words("a b", 4, 1) == ["a b"]
    assert chunk_words("   ", 4, 1) == []
    every_word = set(" ".join(chunk_words(text, 3, 2)).split())
    assert every_word == set(text.split())


@pytest.mark.parametrize("size,overlap", [(0, 0), (4, 4), (4, -1)])
def test_chunk_words_rejects_bad_args(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("a b c", size, overlap)


def test_chunk_corpus_prepends_title_and_tracks_ids():
    corpus = {"d1": {"title": "T", "text": "a b c d e"}, "d2": {"title": "", "text": ""}}
    texts, ids = chunk_corpus(corpus, 3, 1)
    assert texts == ["T a b c", "T c d e", ""]
    assert ids == ["d1", "d1", "d2"]
    full, fids = chunk_corpus(corpus, None, 0)
    assert full == ["T a b c d e", ""] and fids == ["d1", "d2"]


def test_max_pool_keeps_first_and_stops_at_k():
    ids = ["a", "a", "b", "c"]
    hits = [(1, 0.9), (0, 0.8), (3, 0.7), (2, 0.6)]
    assert max_pool(hits, ids, 10) == ["a", "c", "b"]
    assert max_pool(hits, ids, 2) == ["a", "c"]


def test_read_qrels_tsv(tmp_path):
    p = tmp_path / "q.tsv"
    p.write_text("query-id\tcorpus-id\tscore\n1\t10\t1\n1\t11\t0\n2\t12\t1\n", encoding="utf-8")
    assert read_qrels_tsv(str(p)) == {"1": {"10": 1, "11": 0}, "2": {"12": 1}}


def test_analyzer_stems_and_drops_stopwords():
    assert Analyzer(stem=True)("The running dogs") == ["run", "dog"]
    assert Analyzer(stem=False)("The running dogs") == ["running", "dogs"]


def test_mock_judge_and_unparsed_counted():
    items = [("q", ["the cat sat"], "cat sat"), ("q", ["the cat"], "dog barked"), ("q", ["x"], "  ")]
    r = score_faithfulness(MockJudge(), items)
    assert (r.supported, r.judged, r.unparsed, r.rate) == (1, 2, 1, 0.5)
    assert 0 < r.wilson_95[0] < 0.5 < r.wilson_95[1] < 1


class BagEncoder:
    """Deterministic stand-in for a sentence encoder: hashed bag of words, L2-normalised."""

    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), 64), dtype="float32")
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, sum(map(ord, w)) % 64] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


def synthetic():
    corpus = {
        "d1": {"title": "Vitamin D", "text": "vitamin d deficiency raises fracture risk in older adults " * 3},
        "d2": {"title": "Statins", "text": "statins lower cholesterol and cardiovascular events"},
        "d3": {"title": "Sleep", "text": "short sleep is linked to obesity in children"},
    }
    queries = {"q1": "vitamin d fracture risk", "q2": "statins cholesterol", "q3": "sleep obesity children"}
    qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d3": 1}}
    return Dataset(corpus, queries, qrels)


def test_end_to_end_synthetic(tmp_path):
    from rag_eval_mini.retrieve import DenseRetriever

    ds = synthetic()
    res = run.evaluate(ds, {"bm25": lambda t: Bm25Retriever(t),
                            "dense": lambda t: DenseRetriever(t, encoder=BagEncoder())}, [None, 4], overlap=1)
    assert res["n_queries"] == 3 and res["n_docs"] == 3
    assert set(res["systems"]) == {"bm25/full", "bm25/c4", "dense/full", "dense/c4"}
    bm = res["systems"]["bm25/full"]["metrics"]
    assert bm["ndcg@10"]["mean"] == pytest.approx(1.0) and bm["hit@10"]["mean"] == 1.0
    assert res["systems"]["bm25/c4"]["n_chunks"] > 3
    # 4 systems: 2 same-retriever pairs + 2 same-chunk pairs.
    assert len(res["comparisons"]) == 4
    table = run.markdown_table(res)
    assert "| bm25/full |" in table and "A minus B" in table
    p = tmp_path / "r.json"
    p.write_text(json.dumps(res), encoding="utf-8")
    run.main(["--table", str(p)])


def test_per_query_metrics_missing_query_scores_zero():
    pq = run.per_query_metrics({}, {"q": {"d": 1}}, ["q"])
    assert pq["ndcg@10"] == [0.0] and pq["hit@10"] == [0.0]


def test_dense_embedding_cache_roundtrip(tmp_path):
    from rag_eval_mini.retrieve import DenseRetriever

    texts = ["vitamin d fracture", "statins cholesterol"]
    a = DenseRetriever(texts, encoder=BagEncoder(), cache_dir=str(tmp_path))
    assert len(list(tmp_path.iterdir())) == 1
    b = DenseRetriever(texts, encoder=BagEncoder(), cache_dir=str(tmp_path))
    assert a.search(["statins"], 2) == b.search(["statins"], 2)
    hits = a.search(["statins"], 5)[0]
    assert len(hits) == 2 and hits[0][0] == 1  # k is capped at the index size
