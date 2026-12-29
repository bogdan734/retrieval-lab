# retrieval-lab: which retrieval should a RAG system use?

**Short answer.** Measure BM25 and your dense model on your own queries first. If they score close, fuse them: it costs almost nothing, and here it helped or tied. If the dense model is far ahead, use it alone, because fusion then drags it down. A better embedding model moved the score more than fusion or a small reranker did.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gain-dark.svg">
  <img src="assets/gain-light.svg" width="640" alt="Gain in nDCG@10 over BM25 for five retrieval methods on SciFact, NFCorpus and FiQA, with paired 95% intervals. The largest gain is Qwen3 dense on FiQA, +0.214.">
</picture>

BM25, two dense models, hybrid and reranked retrieval on three public BEIR datasets, with the same queries for every method and a paired 95% interval on every difference.

## Why it matters

Retrieval decides what a RAG system can answer, and the usual advice is "use hybrid and add a reranker". With the stronger dense model here, fusion helped on one set, changed nothing measurable on the second and hurt on the third. The reranker did not pay on any of them. Averages alone hide this: on SciFact the E5 model looks 0.018 better than BM25, and the interval says it could be noise.

| Decision | Evidence |
|---|---|
| Fuse BM25 with dense when they score close | With E5, hybrid beats dense on SciFact (+0.023 [+0.001, +0.046]) and NFCorpus (+0.026 [+0.013, +0.040]) |
| Don't fuse when dense is far ahead | On FiQA with Qwen3, fusion loses 0.065 [0.046, 0.084] |
| Spend on the embedding model first | Qwen3 over E5: +0.078 [+0.058, +0.099] on FiQA, +0.032 [+0.019, +0.046] on NFCorpus, a tie on SciFact, for 76 to 106 ms a query instead of 11 to 13 |
| Test a reranker before paying for it | This small one added +0.002 and +0.005 (both intervals cover zero), lost 0.028 [−0.057, 0.000] on SciFact and made a query 30 to 40 times slower |

## Quick start

Check the nDCG scores and the intervals over BM25 without a GPU or a download. Standard library only, about 20 seconds:

```bash
git clone https://github.com/bogdan734/retrieval-lab && cd retrieval-lab
python scripts/recompute.py       # rebuilds them from the per-query scores and redraws the chart above
```

Run the whole experiment:

```bash
pip install -r requirements.txt
python -m retrieval.experiments   # downloads SciFact, NFCorpus and FiQA; ~25 min on an M3 Max, about an hour more for the Qwen3 embeddings
python -m retrieval.plot          # prints the table and redraws assets/ndcg.png
scripts/check                     # ruff and the tests
```

## Results

| Dataset | Method | nDCG@10 | Gain over BM25 (95% CI) | Recall@100 | ms per query |
|---|---|---|---|---|---|
| scifact | BM25 | 0.676 |  | 0.925 | 0.3 |
| scifact | dense (e5) | 0.694 | +0.018 [-0.019, +0.054] | 0.939 | 11.3 |
| scifact | hybrid (RRF) | 0.717 | +0.042 [+0.017, +0.066] | 0.959 | 11.6 |
| scifact | hybrid + rerank | 0.689 | +0.013 [-0.016, +0.041] | 0.959 | 478.9 |
| scifact | dense (Qwen3) | 0.703 | +0.027 [-0.009, +0.062] | 0.950 | 106.4 |
| scifact | hybrid (Qwen3) | 0.741 | +0.065 [+0.043, +0.087] | 0.960 | 106.8 |
| nfcorpus | BM25 | 0.323 |  | 0.258 | 0.2 |
| nfcorpus | dense (e5) | 0.326 | +0.003 [-0.016, +0.022] | 0.285 | 11.3 |
| nfcorpus | hybrid (RRF) | 0.352 | +0.029 [+0.017, +0.041] | 0.291 | 11.6 |
| nfcorpus | hybrid + rerank | 0.354 | +0.031 [+0.018, +0.045] | 0.291 | 490.8 |
| nfcorpus | dense (Qwen3) | 0.358 | +0.035 [+0.017, +0.053] | 0.338 | 76.1 |
| nfcorpus | hybrid (Qwen3) | 0.364 | +0.041 [+0.030, +0.053] | 0.329 | 76.4 |
| fiqa | BM25 | 0.245 |  | 0.544 | 0.6 |
| fiqa | dense (e5) | 0.381 | +0.136 [+0.113, +0.160] | 0.705 | 12.5 |
| fiqa | hybrid (RRF) | 0.370 | +0.125 [+0.109, +0.141] | 0.696 | 13.3 |
| fiqa | hybrid + rerank | 0.374 | +0.129 [+0.109, +0.150] | 0.696 | 396.6 |
| fiqa | dense (Qwen3) | 0.459 | +0.214 [+0.190, +0.239] | 0.790 | 102.5 |
| fiqa | hybrid (Qwen3) | 0.395 | +0.150 [+0.134, +0.166] | 0.757 | 103.3 |

300, 323 and 648 test queries. Latency is the median per query on an M3 Max (MPS), including encoding the query.

## What is compared

- **BM25**, written from scratch on a sparse matrix (Okapi, Porter stemming, Anserini's k1 = 0.9, b = 0.4).
- **Dense**, two bi-encoders: multilingual E5-base with its "query:" and "passage:" prefixes, and Qwen3-Embedding-0.6B with one generic instruction on the query side.
- **Hybrid**: reciprocal rank fusion (RRF, k = 60) of the top 100 from BM25 and from a dense model.
- **Hybrid + rerank**: the E5 hybrid's top 100 re-scored by the MS MARCO MiniLM cross-encoder.

nDCG@10 has linear gains, as trec_eval computes it. Every comparison is paired: the same queries, the per-query difference, 10,000 bootstrap resamples ([`retrieval/metrics.py`](retrieval/metrics.py)).

**The BM25 is checked against the reference.** The BEIR paper reports Anserini's BM25 at 0.665 (SciFact), 0.325 (NFCorpus) and 0.236 (FiQA). This one gives 0.676, 0.323 and 0.245 with Porter stemming, and 0.661, 0.309 and 0.236 without it. The remaining gap is tokenization detail. [`tests/test_bm25_metrics.py`](tests/test_bm25_metrics.py) checks one score against the textbook formula by hand.

## What this does not show

- Three English datasets. Your documents may behave like none of them.
- One reranker, a 22M-parameter MS MARCO cross-encoder from 2021. It says nothing about larger or newer ones.
- RRF gives both lists the same weight. A tuned weight could do better when one retriever is ahead.
- Both dense models are off-the-shelf checkpoints. Their training sets were not checked for overlap with the training splits of these datasets.

## References

- Thakur et al., 2021. [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663).
- Wang et al., 2024. [Multilingual E5 Text Embeddings](https://arxiv.org/abs/2402.05672).
- Zhang et al., 2025. [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176).
- Cormack, Clarke and Büttcher, 2009. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR.

## License

Apache-2.0, see [LICENSE](LICENSE). The BEIR datasets keep their own licenses and are downloaded, not redistributed.
