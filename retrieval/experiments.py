import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from retrieval.bm25 import BM25
from retrieval.data import DATA_DIR, load
from retrieval.metrics import ndcg_at_k, paired_bootstrap, recall_at_k, rrf
from retrieval.neural import Dense, Reranker

DATASETS = ("scifact", "nfcorpus", "fiqa")
DEPTH = 100  # first-stage candidates per method, fused by RRF and reranked
METHODS = ("BM25", "dense (e5)", "hybrid (RRF)", "hybrid + rerank")
RESULTS = Path("results/results.json")


def top(scores: np.ndarray, doc_ids: list[str], k: int) -> list[str]:
    best = np.argpartition(-scores, k)[:k]
    return [doc_ids[i] for i in best[np.argsort(-scores[best], kind="stable")]]


def evaluate(name: str, dense: Dense, reranker: Reranker) -> dict:
    """Per-query nDCG@10 and recall@100 and mean latency per query for each method on one dataset."""
    ds = load(name)
    bm25 = BM25(ds.docs)
    vectors = dense.encode_docs(ds.docs, DATA_DIR / name / "e5.npy")
    text = dict(zip(ds.doc_ids, ds.docs, strict=True))
    runs = {m: {"ndcg": [], "recall": [], "ms": []} for m in METHODS}
    for qid, query in ds.queries.items():
        started = time.perf_counter()
        sparse_ranked = top(bm25.scores(query), ds.doc_ids, DEPTH)
        t_bm25 = time.perf_counter()
        dense_ranked = top(vectors @ dense.encode_query(query), ds.doc_ids, DEPTH)
        t_dense = time.perf_counter()
        fused = rrf([sparse_ranked, dense_ranked])[:DEPTH]
        t_fused = time.perf_counter()
        reranked = reranker.rerank(query, fused, [text[d] for d in fused])
        t_rerank = time.perf_counter()
        timings = {
            "BM25": t_bm25 - started,
            "dense (e5)": t_dense - t_bm25,
            "hybrid (RRF)": t_fused - started,
            "hybrid + rerank": t_rerank - started,
        }
        for method, ranked in zip(METHODS, (sparse_ranked, dense_ranked, fused, reranked), strict=True):
            runs[method]["ndcg"].append(ndcg_at_k(ranked, ds.qrels[qid]))
            runs[method]["recall"].append(recall_at_k(ranked, ds.qrels[qid]))
            runs[method]["ms"].append(1000 * timings[method])
    return {"docs": len(ds.docs), "queries": len(ds.queries), "runs": runs}


def summary(results: dict) -> dict:
    """Mean scores, and the gain of every method over BM25 with a paired 95% bootstrap interval."""
    out = {}
    for name, res in results.items():
        base = res["runs"]["BM25"]["ndcg"]
        out[name] = {}
        for method, run in res["runs"].items():
            gain, ci = paired_bootstrap(base, run["ndcg"])
            out[name][method] = {
                "ndcg@10": sum(run["ndcg"]) / len(run["ndcg"]),
                "recall@100": sum(run["recall"]) / len(run["recall"]),
                "ms_per_query": float(np.median(run["ms"])),
                "gain_over_bm25": gain,
                "gain_ci": ci,
            }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m retrieval.experiments",
        description="Evaluate every method on every dataset.",
    ).parse_args(argv)
    dense, reranker = Dense(), Reranker()
    results = {name: evaluate(name, dense, reranker) for name in DATASETS}
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"summary": summary(results), "per_query": results}))
    print(json.dumps(summary(results), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
