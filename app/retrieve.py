"""Three retrieval modes over one index: sparse, dense, and hybrid (RRF).

Keeping all three behind one interface is what makes the eval honest: the same
queries run through each mode and the numbers are compared directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .chunk import Chunk
from .store import Index


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 0-based position in this result list


def _order(scores: np.ndarray) -> list[int]:
    """Chunk indices sorted by score, highest first."""
    return list(np.argsort(scores)[::-1])


def _reciprocal_rank_fusion(rank_lists: list[list[int]], k: int) -> dict[int, float]:
    """Combine ranked lists by summing 1 / (k + rank), with rank 1-based
    (position + 1). Order, not score scale, is what carries over, so BM25 and
    cosine scales never need normalizing."""
    fused: dict[int, float] = {}
    for ranks in rank_lists:
        for position, idx in enumerate(ranks):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + position + 1)
    return fused


class Retriever:
    MODES = ("sparse", "dense", "hybrid")

    def __init__(self, index: Index) -> None:
        self.index = index

    def search(self, query: str, mode: str = "hybrid", top_k: int | None = None) -> list[Hit]:
        top_k = top_k or config.DEFAULT_TOP_K
        chunks = self.index.chunks

        if mode == "sparse":
            scores = self.index.sparse_scores(query)
            order = _order(scores)
            return [Hit(chunks[i], float(scores[i]), r) for r, i in enumerate(order[:top_k])]

        if mode == "dense":
            scores = self.index.dense_scores(query)
            order = _order(scores)
            return [Hit(chunks[i], float(scores[i]), r) for r, i in enumerate(order[:top_k])]

        if mode == "hybrid":
            dense_order = _order(self.index.dense_scores(query))
            sparse_order = _order(self.index.sparse_scores(query))
            fused = _reciprocal_rank_fusion([dense_order, sparse_order], config.RRF_K)
            ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
            return [Hit(chunks[i], score, r) for r, (i, score) in enumerate(ranked[:top_k])]

        raise ValueError(f"unknown mode: {mode!r} (expected one of {self.MODES})")
