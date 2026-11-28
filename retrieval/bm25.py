import re
from collections import Counter
from functools import lru_cache

import numpy as np
from nltk.stem import PorterStemmer
from scipy import sparse

# A short English stop list plus the Porter stemmer, as in the Anserini baselines BEIR reports.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "were",
        "which",
        "with",
        "what",
        "when",
        "where",
        "who",
        "why",
        "how",
        "do",
        "does",
        "did",
        "not",
        "no",
        "can",
    ]
)
TOKEN = re.compile(r"[a-z0-9]+")
_stem = lru_cache(maxsize=None)(PorterStemmer().stem)


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over a sparse term-document matrix. k1=0.9 and b=0.4 are the Anserini defaults
    that the BEIR baselines use."""

    def __init__(self, docs: list[str], k1: float = 0.9, b: float = 0.4):
        self.vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(docs))
        for d, doc in enumerate(docs):
            counts = Counter(tokenize(doc))
            lengths[d] = sum(counts.values())
            for term, tf in counts.items():
                rows.append(self.vocab.setdefault(term, len(self.vocab)))
                cols.append(d)
                vals.append(tf)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.vocab), len(docs)), dtype=np.float32)
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        tf = tf.tocoo()
        weights = tf.data * (k1 + 1) / (tf.data + norm[tf.col])
        self.weights = sparse.csr_matrix((weights, (tf.row, tf.col)), shape=tf.shape)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document; query terms count once each, as in Anserini."""
        ids = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not ids:
            return np.zeros(self.weights.shape[1], dtype=np.float32)
        return np.asarray(self.idf[ids] @ self.weights[ids]).ravel()
