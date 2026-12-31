"""Rust metrics against independent pure-Python reference implementations and hand values."""

import math
import random

import pytest

from rag_eval_mini import _core


def ref_ndcg(ranked, qrels, k):
    rel = [g for g in qrels.values() if g > 0]
    if not rel:
        return None
    seen, top = set(), []
    for d in ranked:
        if d not in seen:
            seen.add(d)
            top.append(d)
    dcg = sum(max(qrels.get(d, 0), 0) / math.log2(i + 2) for i, d in enumerate(top[:k]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(rel, reverse=True)[:k]))
    return dcg / idcg


def ref_recall(ranked, qrels, k):
    rel = {d for d, g in qrels.items() if g > 0}
    if not rel:
        return None
    top = list(dict.fromkeys(ranked))[:k]
    return len(rel & set(top)) / len(rel)


def ref_mrr(ranked, qrels, k):
    if not any(g > 0 for g in qrels.values()):
        return None
    for i, d in enumerate(list(dict.fromkeys(ranked))[:k]):
        if qrels.get(d, 0) > 0:
            return 1 / (i + 1)
    return 0.0


def test_hand_values():
    qr = {"a": 1, "b": 1}
    assert _core.ndcg_at_k(["a", "x", "b"], qr, 10) == pytest.approx(1.5 / (1 + 1 / math.log2(3)))
    assert _core.recall_at_k(["a", "x"], qr, 10) == 0.5
    assert _core.mrr_at_k(["x", "y", "b"], qr, 10) == pytest.approx(1 / 3)
    assert _core.hit_at_k(["x"], qr, 10) is False
    assert _core.ndcg_at_k(["a"], {"a": 0}, 10) is None


@pytest.mark.parametrize("seed", range(25))
def test_random_parity(seed):
    rng = random.Random(seed)
    pool = [f"d{i}" for i in range(30)]
    ranked = [rng.choice(pool) for _ in range(rng.randint(0, 40))]
    qrels = {d: rng.choice([0, 1, 2]) for d in rng.sample(pool, rng.randint(1, 8))}
    for k in (1, 5, 10, 100):
        for rust, ref in ((_core.ndcg_at_k, ref_ndcg), (_core.recall_at_k, ref_recall), (_core.mrr_at_k, ref_mrr)):
            got, want = rust(ranked, qrels, k), ref(ranked, qrels, k)
            assert (got is None and want is None) or got == pytest.approx(want, abs=1e-12)


def test_wilson_matches_formula():
    lo, hi = _core.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert _core.wilson(0, 0) == (0.0, 1.0)


def test_bootstrap_seeded_and_paired():
    xs = [i % 2 for i in range(100)]
    assert _core.bootstrap_mean(xs, 500, 0.05, 1) == _core.bootstrap_mean(xs, 500, 0.05, 1)
    m, lo, hi = _core.bootstrap_mean(xs, 500, 0.05, 1)
    assert m == 0.5 and lo < 0.5 < hi
    d, lo, hi = _core.paired_bootstrap([0.3] * 10, [0.1] * 10)
    assert d == pytest.approx(0.2) and lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
    with pytest.raises(ValueError):
        _core.paired_bootstrap([1.0], [1.0, 2.0])
    assert _core.bootstrap_mean([]) is None


def test_bm25_binding():
    idx = _core.Bm25([["cat", "sat"], ["dog"], ["cat", "cat", "cat"]])
    assert len(idx) == 3
    assert [d for d, _ in idx.search(["cat"], 10)] == [2, 0]
    assert idx.search_batch([["dog"], ["zebra"]], 5) == [[(1, pytest.approx(idx.search(["dog"], 1)[0][1]))], []]
    assert _core.tokenize("COVID-19 Cases") == ["covid", "19", "cases"]
