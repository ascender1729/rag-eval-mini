"""Evaluate BM25 and dense retrieval on SciFact at several chunk sizes.

python -m rag_eval_mini.run --out results/scifact.json
python -m rag_eval_mini.run --table results/scifact.json   # print the README table
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

from rag_eval_mini import _core
from rag_eval_mini.chunking import chunk_corpus, max_pool

N_BOOT = 2000
SEED = 20261231


def per_query_metrics(ranked: Mapping[str, list[str]], qrels: Mapping[str, Mapping[str, int]],
                      qids: Sequence[str]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {"ndcg@10": [], "recall@10": [], "recall@100": [], "mrr@10": [], "hit@10": []}
    for q in qids:
        r, qr = ranked.get(q, []), dict(qrels[q])
        out["ndcg@10"].append(_core.ndcg_at_k(r, qr, 10))
        out["recall@10"].append(_core.recall_at_k(r, qr, 10))
        out["recall@100"].append(_core.recall_at_k(r, qr, 100))
        out["mrr@10"].append(_core.mrr_at_k(r, qr, 10))
        out["hit@10"].append(float(_core.hit_at_k(r, qr, 10)))
    return out


def summarize(pq: Mapping[str, list[float]], seed: int = SEED) -> dict:
    s = {}
    for m, xs in pq.items():
        mean, lo, hi = _core.bootstrap_mean(xs, N_BOOT, 0.05, seed)
        s[m] = {"mean": mean, "boot95": [lo, hi]}
    hits = pq["hit@10"]
    s["hit@10"]["wilson95"] = list(_core.wilson(int(sum(hits)), len(hits)))
    return s


def run_system(corpus, queries: Mapping[str, str], qids: Sequence[str], make: Callable,
               chunk_size: int | None, overlap: int, depth: int = 100) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    texts, doc_ids = chunk_corpus(corpus, chunk_size, overlap)
    retriever = make(texts)
    t_index = time.perf_counter() - t0
    # Enough chunks that `depth` distinct docs survive pooling even if one doc owns many hits.
    per_doc = max(Counter(doc_ids).values())
    chunk_k = min(len(texts), depth * per_doc)
    t1 = time.perf_counter()
    hits = retriever.search([queries[q] for q in qids], chunk_k)
    t_search = time.perf_counter() - t1
    ranked = {q: max_pool(h, doc_ids, depth) for q, h in zip(qids, hits)}
    info = {"n_chunks": len(texts), "max_chunks_per_doc": per_doc, "chunk_k": chunk_k,
            "index_seconds": round(t_index, 2), "search_seconds": round(t_search, 2)}
    return ranked, info


def system_name(retriever: str, chunk: int | None) -> str:
    return f"{retriever}/{'full' if chunk is None else f'c{chunk}'}"


def evaluate(ds, retrievers: Mapping[str, Callable], chunk_sizes: Sequence[int | None], overlap: int) -> dict:
    qids = sorted(ds.queries)
    per_query, systems = {}, {}
    for rname, make in retrievers.items():
        for c in chunk_sizes:
            name = system_name(rname, c)
            ranked, info = run_system(ds.corpus, ds.queries, qids, make, c, overlap)
            pq = per_query_metrics(ranked, ds.qrels, qids)
            per_query[name] = pq
            systems[name] = {"retriever": rname, "chunk_words": c, "overlap_words": None if c is None else overlap,
                             **info, "metrics": summarize(pq)}
            print(f"{name:14} nDCG@10 {systems[name]['metrics']['ndcg@10']['mean']:.4f} "
                  f"R@100 {systems[name]['metrics']['recall@100']['mean']:.4f}", flush=True)
    comparisons = []
    names = list(systems)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            same_r = systems[a]["retriever"] == systems[b]["retriever"]
            same_c = systems[a]["chunk_words"] == systems[b]["chunk_words"]
            if not (same_r or same_c):
                continue
            d, lo, hi = _core.paired_bootstrap(per_query[a]["ndcg@10"], per_query[b]["ndcg@10"], N_BOOT, 0.05, SEED)
            comparisons.append({"a": a, "b": b, "metric": "ndcg@10", "mean_diff_a_minus_b": d, "paired_boot95": [lo, hi]})
    return {"n_queries": len(qids), "n_docs": len(ds.corpus), "systems": systems,
            "comparisons": comparisons, "per_query_ndcg@10": {k: v["ndcg@10"] for k, v in per_query.items()},
            "qids": qids}


def markdown_table(res: dict) -> str:
    rows = ["| System | Chunks | nDCG@10 (95% CI) | Recall@100 (95% CI) | MRR@10 | Hit@10 (Wilson 95%) |",
            "|---|---|---|---|---|---|"]
    for name, s in res["systems"].items():
        m = s["metrics"]
        f = lambda k: f"{m[k]['mean']:.3f} ({m[k]['boot95'][0]:.3f}-{m[k]['boot95'][1]:.3f})"  # noqa: E731
        h = m["hit@10"]
        rows.append(f"| {name} | {s['n_chunks']} | {f('ndcg@10')} | {f('recall@100')} | {m['mrr@10']['mean']:.3f} | "
                    f"{h['mean']:.3f} ({h['wilson95'][0]:.3f}-{h['wilson95'][1]:.3f}) |")
    rows += ["", "| A | B | nDCG@10 A minus B (paired 95% CI) |", "|---|---|---|"]
    for c in res["comparisons"]:
        lo, hi = c["paired_boot95"]
        rows.append(f"| {c['a']} | {c['b']} | {c['mean_diff_a_minus_b']:+.3f} ({lo:+.3f} to {hi:+.3f}) |")
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/scifact.json")
    ap.add_argument("--chunks", nargs="+", default=["full", "128", "256"], help="'full' or word counts")
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--retrievers", nargs="+", default=["bm25", "dense"], choices=["bm25", "dense"])
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads for the dense encoder")
    ap.add_argument("--emb-cache", default="data/emb_cache", help="document-embedding cache dir ('' to disable)")
    ap.add_argument("--table", metavar="RESULTS_JSON", help="print the markdown table for a results file and exit")
    a = ap.parse_args(argv)
    if a.table:
        with open(a.table, encoding="utf-8") as f:
            print(markdown_table(json.load(f)))
        return

    from rag_eval_mini.data import CORPUS_REV, QRELS_REV, load_scifact
    from rag_eval_mini.retrieve import Bm25Retriever, DenseRetriever

    chunks = [None if c == "full" else int(c) for c in a.chunks]
    if "dense" in a.retrievers:
        import torch

        torch.set_num_threads(a.threads)
    factories = {"bm25": lambda t: Bm25Retriever(t),
                 "dense": lambda t: DenseRetriever(t, cache_dir=a.emb_cache or None)}
    t0 = time.perf_counter()
    ds = load_scifact()
    res = evaluate(ds, {r: factories[r] for r in a.retrievers}, chunks, a.overlap)
    res["config"] = {"dataset": "BeIR/scifact test", "corpus_revision": CORPUS_REV, "qrels_revision": QRELS_REV, "bm25": {"k1": 1.2, "b": 0.75,
                     "analyzer": "lowercase, alnum split, Lucene English stopwords, Snowball English stemmer"},
                     "dense_model": "sentence-transformers/all-MiniLM-L6-v2 (CPU, max_seq_length default)",
                     "faiss_index": "IndexFlatIP over L2-normalised embeddings", "pooling": "max over chunks",
                     "bootstrap": {"n": N_BOOT, "seed": SEED, "unit": "query"}, "torch_threads": a.threads, "python": platform.python_version(),
                     "platform": platform.platform()}
    res["wall_seconds"] = round(time.perf_counter() - t0, 1)
    import os

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(markdown_table(res))


if __name__ == "__main__":
    main()
