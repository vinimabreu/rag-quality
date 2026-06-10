"""In-memory index: the chunks, their dense vectors, and a BM25 index."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .chunk import Chunk, chunk_document
from .embed import DenseEmbedder
from .sparse import BM25Index


class Index:
    def __init__(self, embedder: DenseEmbedder | None = None) -> None:
        self.chunks: list[Chunk] = []
        self.embedder = embedder or DenseEmbedder()
        self.matrix: np.ndarray | None = None  # (n_chunks, dim), L2-normalized
        self.bm25: BM25Index | None = None

    def add_documents(self, docs: Iterable[tuple[str, str]]) -> None:
        """docs: iterable of (doc_id, text). Builds both retrieval indexes."""
        for doc_id, text in docs:
            self.chunks.extend(chunk_document(doc_id, text))
        if not self.chunks:
            raise ValueError("no chunks produced from the given documents")
        texts = [c.text for c in self.chunks]
        self.matrix = self.embedder.encode(texts)
        self.bm25 = BM25Index(texts)

    def dense_scores(self, query: str) -> np.ndarray:
        query_vec = self.embedder.encode([query])[0]
        return self.matrix @ query_vec  # cosine, since both sides are normalized

    def sparse_scores(self, query: str) -> np.ndarray:
        return self.bm25.scores(query)
