"""Top-level RAG: build an index from a corpus, retrieve, optionally answer."""

from __future__ import annotations

from collections.abc import Iterable

from . import config, observability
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
        with observability.span("rag.answer", "answer a query end to end") as sp:
            sp.set_data("query", query)
            sp.set_data("mode", mode)
            sp.set_data("top_k", top_k or config.DEFAULT_TOP_K)

            with observability.span("rag.retrieve", "retrieve passages") as retrieve_span:
                hits = self.search(query, mode=mode, top_k=top_k)
                retrieve_span.set_data("n_hits", len(hits))
                retrieve_span.set_data("top_score", hits[0].score if hits else None)
                retrieve_span.set_data("hit_ids", [h.chunk.id for h in hits])

            confidence = self.confidence(query)
            sp.set_data("confidence", confidence)

            from .generate import ABSTENTION  # cheap import, no SDK

            abstained = confidence < config.ABSTAIN_THRESHOLD
            sp.set_data("abstained", abstained)
            if abstained:
                return ABSTENTION, hits, confidence

            from .generate import Generator  # lazy: needs anthropic + API key

            return Generator().answer(query, hits), hits, confidence
