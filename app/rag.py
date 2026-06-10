"""Top-level RAG: build an index from a corpus, retrieve, optionally answer."""

from __future__ import annotations

from collections.abc import Iterable

from . import config
from .embed import DenseEmbedder
from .retrieve import Hit, Retriever
from .store import Index


class RAG:
    def __init__(self, embedder: DenseEmbedder | None = None) -> None:
        self.index = Index(embedder=embedder)
        self.retriever: Retriever | None = None

    def ingest(self, docs: Iterable[tuple[str, str]]) -> None:
        self.index.add_documents(docs)
        self.retriever = Retriever(self.index)

    def search(self, query: str, mode: str = "hybrid", top_k: int | None = None) -> list[Hit]:
        if self.retriever is None:
            raise RuntimeError("ingest documents before searching")
        return self.retriever.search(query, mode=mode, top_k=top_k)

    def confidence(self, query: str) -> float:
        """Best dense cosine over the corpus: an interpretable 0..1 relevance
        signal, independent of the ranking mode used."""
        return float(self.index.dense_scores(query).max())

    def answer(self, query: str, mode: str = "hybrid", top_k: int | None = None) -> tuple[str, list[Hit], float]:
        """Returns (answer, hits, confidence). If confidence is below the
        abstention threshold the question is refused without calling the LLM."""
        hits = self.search(query, mode=mode, top_k=top_k)
        confidence = self.confidence(query)

        from .generate import ABSTENTION  # cheap import, no SDK

        if confidence < config.ABSTAIN_THRESHOLD:
            return ABSTENTION, hits, confidence

        from .generate import Generator  # lazy: needs anthropic + API key

        return Generator().answer(query, hits), hits, confidence
