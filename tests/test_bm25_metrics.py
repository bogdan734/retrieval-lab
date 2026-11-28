import math

import numpy as np
import pytest

from retrieval.bm25 import BM25, tokenize
from retrieval.metrics import ndcg_at_k, paired_bootstrap, recall_at_k, rrf

DOCS = [
    "the cat sat on the mat",
    "dogs chase cats",
    "a treatise on mats and rugs",
    "quantum chromodynamics",
]


def test_tokenize_lowercases_drops_stopwords_and_stems():
    assert tokenize("The Cats, and THE mats!") == ["cat", "mat"]


def test_bm25_ranks_the_matching_document_first():
    index = BM25(DOCS)
    assert int(np.argmax(index.scores("quantum"))) == 3
    assert int(np.argmax(index.scores("cat mat"))) == 0


def test_bm25_matches_the_textbook_formula_on_one_document():
    index = BM25(DOCS, k1=1.2, b=0.75)
    n, df = len(DOCS), 1
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    lengths = [len(tokenize(d)) for d in DOCS]
    tf, dl, avg = 1, lengths[3], sum(lengths) / n
    expected = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avg))
    assert index.scores("quantum")[3] == pytest.approx(expected, rel=1e-5)


def test_unknown_terms_score_zero():
    assert not BM25(DOCS).scores("zzz").any()


def test_ndcg_is_one_for_the_ideal_ranking_and_lower_otherwise():
    rel = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], rel) == pytest.approx(1.0)
    swapped = (1 / 1 + 2 / math.log2(3)) / (2 / 1 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], rel) == pytest.approx(swapped)


def test_ndcg_only_counts_the_top_k():
    assert ndcg_at_k(["x"] * 10 + ["a"], {"a": 1}) == 0.0


def test_recall_at_k():
    assert recall_at_k(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}, k=2) == pytest.approx(1 / 3)


def test_rrf_rewards_documents_ranked_high_in_both_lists():
    assert rrf([["a", "b", "c"], ["b", "a", "d"]])[:2] == ["a", "b"]
    assert rrf([["a", "b"], ["b", "c"]])[0] == "b"


def test_paired_bootstrap_interval_contains_the_mean_and_is_deterministic():
    a = [0.1, 0.5, 0.3, 0.9, 0.2] * 20
    b = [x + 0.05 for x in a]
    mean, (low, high) = paired_bootstrap(a, b)
    assert mean == pytest.approx(0.05)
    assert low <= mean <= high
    assert paired_bootstrap(a, b) == (mean, (low, high))
