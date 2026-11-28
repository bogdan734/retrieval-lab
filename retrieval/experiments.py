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
METHODS = ("BM25", "dense (e5)", "hybrid (RRF)", "hybrid + rerank", "dense (Qwen3)", "hybrid (Qwen3)")
RESULTS = Path("results/results.json")


def top(scores: np.ndarray, doc_ids: list[str], k: int) -> list[str]:
    best = np.argpartition(-scores, k)[:k]
    return [doc_ids[i] for i in best[np.argsort(-scores[best], kind="stable")]]


def evaluate(name: str, methods: list[str], models: dict) -> dict:
    """Per-query nDCG@10, recall@100 and latency for the given methods on one dataset. Latency covers
    everything a method needs, so a hybrid includes BM25 and the dense search."""
    ds = load(name)
    bm25 = BM25(ds.docs)
    vectors = {k: m.encode_docs(ds.docs, DATA_DIR / name) for k, m in models.items() if k in ("e5", "qwen3")}
    text = dict(zip(ds.doc_ids, ds.docs, strict=True))
    runs = {m: {"ndcg": [], "recall": [], "ms": []} for m in methods}
    for qid, query in ds.queries.items():
        ranked, ms = {}, {}
        start = time.perf_counter()
        ranked["BM25"] = top(bm25.scores(query), ds.doc_ids, DEPTH)
        ms["BM25"] = time.perf_counter() - start
        for key, label in (("e5", "e5"), ("qwen3", "Qwen3")):
            if key in vectors:
                t = time.perf_counter()
                ranked[f"dense ({label})"] = top(vectors[key] @ models[key].encode_query(query), ds.doc_ids, DEPTH)
                ms[f"dense ({label})"] = time.perf_counter() - t
        for key, method in (("e5", "hybrid (RRF)"), ("qwen3", "hybrid (Qwen3)")):
            if key in vectors:
                dense = "dense (e5)" if key == "e5" else "dense (Qwen3)"
                t = time.perf_counter()
                ranked[method] = rrf([ranked["BM25"], ranked[dense]])[:DEPTH]
                ms[method] = ms["BM25"] + ms[dense] + time.perf_counter() - t
        if "hybrid + rerank" in methods:
            t = time.perf_counter()
            fused = ranked["hybrid (RRF)"]
            ranked["hybrid + rerank"] = models["rerank"].rerank(query, fused, [text[d] for d in fused])
            ms["hybrid + rerank"] = ms["hybrid (RRF)"] + time.perf_counter() - t
        for method in methods:
            runs[method]["ndcg"].append(ndcg_at_k(ranked[method], ds.qrels[qid]))
            runs[method]["recall"].append(recall_at_k(ranked[method], ds.qrels[qid]))
            runs[method]["ms"].append(1000 * ms[method])
    return {"docs": len(ds.docs), "queries": len(ds.queries), "runs": runs}


def summary(results: dict) -> dict:
    """Mean scores, and the gain of every method over BM25 with a paired 95% bootstrap interval."""
    out = {}
    for name, res in results.items():
        base = res["runs"]["BM25"]["ndcg"]
        out[name] = {}
        for method in (m for m in METHODS if m in res["runs"]):
            run = res["runs"][method]
            gain, ci = paired_bootstrap(base, run["ndcg"])
            out[name][method] = {
                "ndcg@10": sum(run["ndcg"]) / len(run["ndcg"]),
                "recall@100": sum(run["recall"]) / len(run["recall"]),
                "ms_per_query": float(np.median(run["ms"])),
                "gain_over_bm25": gain,
                "gain_ci": ci,
            }
    return out


def plan(missing: list[str]) -> list[str]:
    """The methods to run so the missing ones can be computed, in METHODS order."""
    methods = set(missing) | {"BM25"}
    if methods & {"hybrid (RRF)", "hybrid + rerank"}:
        methods |= {"dense (e5)", "hybrid (RRF)"}
    if "hybrid (Qwen3)" in methods:
        methods.add("dense (Qwen3)")
    return [m for m in METHODS if m in methods]


def load_models(methods: list[str]) -> dict:
    models = {}
    if "dense (e5)" in methods:
        models["e5"] = Dense("e5")
    if "dense (Qwen3)" in methods:
        models["qwen3"] = Dense("qwen3")
    if "hybrid + rerank" in methods:
        models["rerank"] = Reranker()
    return models


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m retrieval.experiments",
        description="Evaluate every method on every dataset; methods already in results/results.json are kept.",
    ).parse_args(argv)
    results = json.loads(RESULTS.read_text())["per_query"] if RESULTS.exists() else {}
    for name in DATASETS:
        missing = [m for m in METHODS if m not in results.get(name, {}).get("runs", {})]
        if not missing:
            continue
        methods = plan(missing)
        fresh = evaluate(name, methods, load_models(methods))
        results.setdefault(name, fresh)["runs"].update({m: fresh["runs"][m] for m in missing})
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps({"summary": summary(results), "per_query": results}))
    print(json.dumps(summary(results), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
