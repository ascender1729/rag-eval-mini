"""Download and load BEIR SciFact (test split) from the Hugging Face Hub.

The data is fetched at run time into the local HF cache and is never committed here.
Revisions are pinned so a rerun reads the same files.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass

CORPUS_REPO = "BeIR/scifact"
CORPUS_REV = "b3b5335604bf5ee3c4447671af975ea25143d4f5"
QRELS_REPO = "BeIR/scifact-qrels"
QRELS_REV = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"


@dataclass
class Dataset:
    corpus: dict[str, dict[str, str]]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def read_qrels_tsv(path: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    return qrels


def load_scifact() -> Dataset:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    corpus_fp = hf_hub_download(CORPUS_REPO, "corpus/corpus-00000-of-00001.parquet",
                                repo_type="dataset", revision=CORPUS_REV)
    queries_fp = hf_hub_download(CORPUS_REPO, "queries/queries-00000-of-00001.parquet",
                                 repo_type="dataset", revision=CORPUS_REV)
    qrels_fp = hf_hub_download(QRELS_REPO, "test.tsv", repo_type="dataset", revision=QRELS_REV)

    cdf = pd.read_parquet(corpus_fp)
    qdf = pd.read_parquet(queries_fp)
    # to_dict, not itertuples: itertuples renames the leading-underscore "_id" column.
    corpus = {str(r["_id"]): {"title": r["title"] or "", "text": r["text"] or ""} for r in cdf.to_dict("records")}
    qrels = read_qrels_tsv(qrels_fp)
    # Only test queries with judgements are scored, as in BEIR.
    queries = {str(r["_id"]): r["text"] for r in qdf.to_dict("records") if str(r["_id"]) in qrels}
    return Dataset(corpus=corpus, queries=queries, qrels=qrels)
