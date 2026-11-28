from pathlib import Path

import numpy as np
import torch

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
EMBEDDER = "intfloat/multilingual-e5-base"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Dense:
    """E5 bi-encoder. E5 was trained with "query: " and "passage: " prefixes, so both are required."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBEDDER, device=DEVICE)

    def encode_docs(self, docs: list[str], cache: Path) -> np.ndarray:
        if cache.exists():
            return np.load(cache)
        vectors = self.model.encode(
            [f"passage: {d}" for d in docs],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
        return vectors

    def encode_query(self, query: str) -> np.ndarray:
        return self.model.encode([f"query: {query}"], normalize_embeddings=True, show_progress_bar=False)[0]


class Reranker:
    """MS MARCO cross-encoder: reads the query and a document together and scores the pair."""

    def __init__(self):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(RERANKER, device=DEVICE, max_length=512)

    def rerank(self, query: str, doc_ids: list[str], docs: list[str]) -> list[str]:
        scores = self.model.predict([(query, d) for d in docs], batch_size=64, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [doc_ids[i] for i in order]
