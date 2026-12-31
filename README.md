# rag-eval-mini

Summary: owner to write.

## What it does

1. Loads the BEIR SciFact test split (5,183 abstracts, 300 judged claims) from the Hugging Face Hub at pinned revisions. The data is downloaded at run time into the local HF cache and is not stored in this repo.
2. Splits each document into word windows (default: whole document, 128 words, 256 words; 32-word overlap) with the title prepended to every chunk.
3. Retrieves with two systems:
   a. BM25 (k1 1.2, b 0.75; lowercase, alphanumeric split, Lucene English stopwords, Snowball English stemmer) implemented in the Rust core.
   b. Dense retrieval with sentence-transformers/all-MiniLM-L6-v2 on CPU and an exact faiss IndexFlatIP over L2-normalised embeddings (cosine).
4. Maps chunk hits back to documents by max pooling (a document scores as its best chunk) and keeps the top 100 documents per query.
5. Scores nDCG@10, Recall@10, Recall@100, MRR@10 and Hit@10 per query in the Rust core, then reports:
   a. a query-level percentile bootstrap 95% interval for each mean (2,000 resamples, fixed seed);
   b. a Wilson 95% interval for Hit@10;
   c. a paired query-level bootstrap 95% interval for the nDCG@10 difference between systems that share a retriever or a chunk size.
6. Writes everything, including per-query nDCG@10, to results/scifact.json.

## Layout

1. src/metrics.rs, src/stats.rs, src/bm25.rs: Rust core (metrics, Wilson and bootstrap intervals with an in-crate SplitMix64 RNG, BM25 with an inverted index).
2. src/lib.rs: PyO3 bindings, built by maturin as rag_eval_mini._core (abi3, Python 3.9+).
3. python/rag_eval_mini/: data loading, chunking and pooling, retrievers, the run script and a faithfulness-judge interface.

## Commands

```
uv venv .venv
uv pip install -p .venv maturin pytest coverage numpy pandas pyarrow huggingface_hub PyStemmer faiss-cpu sentence-transformers
maturin develop --release --uv          # builds the Rust extension into .venv
cargo test                               # Rust unit tests
python -m pytest -q                      # Python tests (parity with pure-Python references, pipeline)
python -m rag_eval_mini.run --out results/scifact.json
python -m rag_eval_mini.run --table results/scifact.json
bash scripts/coverage.sh                 # cargo-llvm-cov + coverage.py
```

## Results (BEIR SciFact test, 300 queries)

Run on 31 Dec 2026, CPU (4 torch threads), wall time 2,038 s, from results/scifact.json. Chunk sizes are in words with a 32-word overlap; "full" is the whole document. Intervals: query-level percentile bootstrap (2,000 resamples, seed 20261231) unless marked Wilson.

| System | Chunks | nDCG@10 (95% CI) | Recall@100 (95% CI) | MRR@10 | Hit@10 (Wilson 95%) |
|---|---|---|---|---|---|
| bm25/full | 5183 | 0.686 (0.644-0.726) | 0.921 (0.890-0.950) | 0.651 | 0.833 (0.787-0.871) |
| bm25/c128 | 11860 | 0.677 (0.635-0.717) | 0.918 (0.887-0.947) | 0.640 | 0.830 (0.783-0.868) |
| bm25/c256 | 6247 | 0.688 (0.645-0.730) | 0.918 (0.888-0.947) | 0.656 | 0.830 (0.783-0.868) |
| dense/full | 5183 | 0.645 (0.601-0.689) | 0.925 (0.893-0.955) | 0.605 | 0.793 (0.744-0.835) |
| dense/c128 | 11860 | 0.666 (0.625-0.708) | 0.937 (0.907-0.963) | 0.617 | 0.840 (0.794-0.877) |
| dense/c256 | 6247 | 0.658 (0.614-0.701) | 0.935 (0.907-0.962) | 0.619 | 0.807 (0.758-0.847) |

| A | B | nDCG@10 A minus B (paired 95% CI) |
|---|---|---|
| bm25/full | bm25/c128 | +0.009 (-0.003 to +0.021) |
| bm25/full | bm25/c256 | -0.003 (-0.011 to +0.004) |
| bm25/full | dense/full | +0.041 (+0.007 to +0.076) |
| bm25/c128 | bm25/c256 | -0.012 (-0.025 to +0.000) |
| bm25/c128 | dense/c128 | +0.010 (-0.023 to +0.045) |
| bm25/c256 | dense/c256 | +0.031 (-0.003 to +0.066) |
| dense/full | dense/c128 | -0.021 (-0.039 to -0.004) |
| dense/full | dense/c256 | -0.013 (-0.025 to -0.002) |
| dense/c128 | dense/c256 | +0.009 (-0.009 to +0.026) |

Comparisons are paired over the same 300 queries. An interval that includes 0 means this run cannot separate the two systems.

## Check against a published number

BEIR (Thakur et al. 2021, arXiv 2104.08663) reports BM25 on SciFact as nDCG@10 0.665 (Table 2) and Recall@100 0.908 (Table 9), using Elasticsearch. This run gives BM25 (whole documents) nDCG@10 0.686 and Recall@100 0.921, which is 0.021 and 0.013 above the paper; the tokenisation and analyzer here are not the Elasticsearch setup BEIR used (see Limits).

For the dense model, the MTEB results repository lists all-MiniLM-L6-v2 on SciFact (model revision 8b3219a9) at nDCG@10 0.64508 and Recall@100 0.925 (https://github.com/embeddings-benchmark/results/blob/main/results/sentence-transformers__all-MiniLM-L6-v2/8b3219a92973c328a8e22fadcfa821b5dc75636a/SciFact.json). This run gives 0.6451 and 0.9250 for dense retrieval over whole documents.

## Tests and coverage

1. cargo test: 22 unit tests pass. cargo llvm-cov (Rust 1.88, llvm-tools 1.88): 100.00% of lines, 99.60% of regions and 100% of functions in bm25.rs, metrics.rs and stats.rs. The PyO3 binding file src/lib.rs is compiled only with the python feature, so llvm-cov does not measure it; pytest exercises every binding.
2. pytest: 41 tests pass, including Rust-versus-pure-Python parity for nDCG, recall and MRR on 25 random seeds x 4 cut-offs, the chunker, max pooling, the embedding cache and a synthetic end-to-end run with a stand-in encoder.
3. coverage.py (branch): 89% overall. data.py is 67% because the Hub download path is not run in tests (no network in tests); run.py is 84% (the CLI path that loads SciFact).

## Faithfulness judge

python/rag_eval_mini/judge.py defines a FaithfulnessJudge interface, a deterministic MockJudge and an aggregator that reports a Wilson interval and counts unparsed verdicts separately. Only the mock is exercised (in tests). No LLM judge was run and no faithfulness numbers are reported.

## Limits

1. One dataset (SciFact, claims against biomedical abstracts) and one dense model (all-MiniLM-L6-v2, 22M parameters). Results do not transfer to other corpora or models without rerunning.
2. all-MiniLM-L6-v2 truncates input at 256 word pieces, so whole-document dense runs see only the start of long abstracts.
3. Retrieval only: no generation step and no faithfulness or answer-quality scores.
4. CPU only, exact (flat) FAISS search; no approximate-index trade-offs are measured.
5. Intervals are over queries (300); they do not cover variation from other corpora, seeds of a trained model, or chunking choices not run here.
6. The BM25 tokenisation, stopword list and stemmer are not the Elasticsearch setup BEIR used, so the BM25 numbers are close to, not identical with, the BEIR paper.
7. Dense encoding is the slow step on CPU (486 to 900 s per system in this run); embeddings are cached under data/emb_cache (git-ignored) so reruns are fast.

## Data licence

The SciFact data is not redistributed here. The BEIR paper lists SciFact under CC BY-NC 2.0; the Hugging Face card for BeIR/scifact shows CC BY-SA 4.0. Check the terms that apply before any use beyond research.

## Licence

Code: Apache-2.0 (LICENSE).
