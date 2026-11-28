# retrieval-lab: which retrieval should a RAG system use?

![BM25, dense, hybrid and reranked retrieval on three BEIR sets](assets/card.png)

Four standard ways to fetch documents for a RAG system, measured on three public BEIR datasets with the same queries, and every difference reported with a paired 95% confidence interval rather than a bare average:

- **BM25**, written from scratch on a sparse matrix (Okapi, Porter stemming, Anserini's k1 = 0.9, b = 0.4);
- **dense**: the multilingual E5-base bi-encoder with its "query:" and "passage:" prefixes;
- **hybrid**: reciprocal rank fusion (RRF) of the top 100 from each;
- **hybrid + rerank**: the fused top 100 re-scored by the MS MARCO MiniLM cross-encoder.

## Quick start

```bash
pip install -r requirements.txt
python -m retrieval.experiments   # downloads SciFact, NFCorpus and FiQA from the BEIR site; ~25 min on an M3 Max
python -m retrieval.plot          # redraws assets/ndcg.png and prints the table
scripts/check                     # ruff and the tests
```

## Results

| Dataset | Method | nDCG@10 | Gain over BM25 (95% CI) | Recall@100 | ms per query |
|---|---|---|---|---|---|
| scifact | BM25 | 0.676 |  | 0.925 | 0.3 |
| scifact | dense (e5) | 0.694 | +0.018 [-0.019, +0.054] | 0.939 | 11.3 |
| scifact | hybrid (RRF) | 0.717 | +0.042 [+0.017, +0.066] | 0.959 | 11.6 |
| scifact | hybrid + rerank | 0.689 | +0.013 [-0.016, +0.041] | 0.959 | 478.9 |
| nfcorpus | BM25 | 0.323 |  | 0.258 | 0.2 |
| nfcorpus | dense (e5) | 0.326 | +0.003 [-0.016, +0.022] | 0.285 | 11.3 |
| nfcorpus | hybrid (RRF) | 0.352 | +0.029 [+0.017, +0.041] | 0.291 | 11.6 |
| nfcorpus | hybrid + rerank | 0.354 | +0.031 [+0.018, +0.045] | 0.291 | 490.8 |
| fiqa | BM25 | 0.245 |  | 0.544 | 0.6 |
| fiqa | dense (e5) | 0.381 | +0.136 [+0.113, +0.160] | 0.705 | 12.5 |
| fiqa | hybrid (RRF) | 0.370 | +0.125 [+0.109, +0.141] | 0.696 | 13.3 |
| fiqa | hybrid + rerank | 0.374 | +0.129 [+0.109, +0.150] | 0.696 | 396.6 |

300, 323 and 648 test queries; latency is the median per query on an M3 Max (MPS), including encoding the query.

![nDCG@10 by method and dataset](assets/ndcg.png)

## What the intervals say

- **Hybrid is the safe default.** It beats BM25 on all three sets with intervals clear of zero, beats dense retrieval on SciFact (+0.023 [+0.001, +0.046]) and NFCorpus (+0.026 [+0.013, +0.040]), and ties it on FiQA (−0.012 [−0.029, +0.006]), at 12 ms a query.
- **Dense alone is a gamble.** It wins big on FiQA's financial questions (+0.136 over BM25) and is no better than BM25 on the scientific and medical sets.
- **The small reranker did not pay.** Over the hybrid ranking it adds +0.002 [−0.010, +0.014] on NFCorpus and +0.005 [−0.012, +0.022] on FiQA, and loses 0.028 [−0.057, 0.000] on SciFact, while making each query 30 to 40 times slower. A general MS MARCO cross-encoder is not a free upgrade on specialist text; test one on your own data before paying for it.
- Averages alone would have told a different story: on SciFact the dense model looks 0.018 better than BM25, but the interval says that could be noise.

## The BM25 is checked against the reference

The BEIR paper reports Anserini's BM25 at 0.665 (SciFact), 0.325 (NFCorpus) and 0.236 (FiQA). This implementation gives 0.676, 0.323 and 0.245 with Porter stemming, and 0.661, 0.309 and 0.236 without it: the remaining gap is tokenization detail, not a different method. [`tests/test_bm25_metrics.py`](tests/test_bm25_metrics.py) also checks one score against the textbook formula by hand.

## Method

- nDCG@10 with linear gains, as trec_eval computes it; recall@100 over each method's top 100.
- Every comparison is paired: the same queries, the per-query difference, 10,000 bootstrap resamples ([`retrieval/metrics.py`](retrieval/metrics.py)).
- RRF uses k = 60 (Cormack et al., 2009).
- Document embeddings are cached in `data/<name>/e5.npy`; a second run takes minutes.

## References

- Thakur et al., 2021. [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663).
- Wang et al., 2024. [Multilingual E5 Text Embeddings](https://arxiv.org/abs/2402.05672).
- Cormack, Clarke and Büttcher, 2009. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR.

## License

Apache-2.0, see [LICENSE](LICENSE). The BEIR datasets keep their own licenses and are downloaded, not redistributed.
