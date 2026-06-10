"""Sparse lexical retrieval via Okapi BM25.

BM25 rewards exact term overlap, so it catches the things embeddings miss:
model codes, identifiers, acronyms, rare proper nouns. That complementarity is
what the hybrid fusion is meant to exploit on queries where dense retrieval
degrades; whether it pays off on a given corpus is what the eval measures.
"""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, chunk_texts: list[str]) -> None:
        self.bm25 = BM25Okapi([tokenize(t) for t in chunk_texts])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
