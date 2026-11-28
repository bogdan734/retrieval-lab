from pathlib import Path

import numpy as np
import torch

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBEDDERS = {
    # E5 was trained with "query: " and "passage: " prefixes, so both are required.
    "e5": {"model": "intfloat/multilingual-e5-base", "query": "query: ", "doc": "passage: ", "batch": 64},
    # Qwen3-Embedding takes an instruction on the query side only, and no prefix on documents.
    "qwen3": {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "query": "Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery: ",
        "doc": "",
        "batch": 16,
    },
}


class Dense:
    """A bi-encoder from EMBEDDERS: documents and queries become unit vectors, ranked by dot product."""

    def __init__(self, key: str):
        from sentence_transformers import SentenceTransformer

        self.key, self.spec = key, EMBEDDERS[key]
        self.model = SentenceTransformer(self.spec["model"], device=DEVICE)
        self.model.max_seq_length = 512  # long documents are cut, as in the BEIR baselines

    def encode_docs(self, docs: list[str], cache_dir: Path) -> np.ndarray:
        cache = cache_dir / f"{self.key}.npy"
        if cache.exists():
            return np.load(cache)
        vectors = self.model.encode(
            [self.spec["doc"] + d for d in docs],
            batch_size=self.spec["batch"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
        return vectors

    def encode_query(self, query: str) -> np.ndarray:
        return self.model.encode([self.spec["query"] + query], normalize_embeddings=True, show_progress_bar=False)[0]


class Reranker:
    """MS MARCO cross-encoder: reads the query and a document together and scores the pair."""

    def __init__(self):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(RERANKER, device=DEVICE, max_length=512)

    def rerank(self, query: str, doc_ids: list[str], docs: list[str]) -> list[str]:
        scores = self.model.predict([(query, d) for d in docs], batch_size=64, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [doc_ids[i] for i in order]
