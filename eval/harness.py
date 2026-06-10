"""Retrieval-quality metrics, comparing sparse / dense / hybrid on a gold set.

A gold item is a question plus the doc ids that genuinely answer it. The
metrics measure whether the retriever surfaces a relevant doc, and how high:

- hit@k    : fraction of questions with a relevant doc in the top k
- mrr      : mean reciprocal rank of the first relevant doc
- recall@k : fraction of a question's relevant docs found in the top k

A chunk counts as relevant when its doc_id is in the gold set, so chunk
granularity does not affect relevance attribution. Note that top-k is applied
to chunks: if several chunks of one relevant doc fill the slice, other relevant
docs just below the cutoff can lower recall@k relative to a doc-level view.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.retrieve import Hit


def hit_at_k(hits: Sequence[Hit], relevant: set[str], k: int) -> float:
    return 1.0 if any(h.chunk.doc_id in relevant for h in hits[:k]) else 0.0


def reciprocal_rank(hits: Sequence[Hit], relevant: set[str]) -> float:
    for position, hit in enumerate(hits):
        if hit.chunk.doc_id in relevant:
            return 1.0 / (position + 1)
    return 0.0


def recall_at_k(hits: Sequence[Hit], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    found = {h.chunk.doc_id for h in hits[:k] if h.chunk.doc_id in relevant}
    return len(found) / len(relevant)


def evaluate(rag, gold: list[dict], modes=("sparse", "dense", "hybrid"), k: int = 5) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for mode in modes:
        hit = mrr = rec = 0.0
        for item in gold:
            relevant = set(item["relevant_doc_ids"])
            hits = rag.search(item["question"], mode=mode, top_k=k)
            hit += hit_at_k(hits, relevant, k)
            mrr += reciprocal_rank(hits, relevant)
            rec += recall_at_k(hits, relevant, k)
        n = len(gold)
        results[mode] = {
            f"hit@{k}": round(hit / n, 3),
            "mrr": round(mrr / n, 3),
            f"recall@{k}": round(rec / n, 3),
        }
    return results
