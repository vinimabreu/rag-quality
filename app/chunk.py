"""Split documents into overlapping word-window chunks."""

from __future__ import annotations

from dataclasses import dataclass

from . import config


@dataclass
class Chunk:
    id: str       # "<doc_id>::<n>"
    doc_id: str
    text: str


def chunk_document(doc_id: str, text: str, size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    """Sliding word window. A document shorter than `size` becomes one chunk."""
    size = config.CHUNK_SIZE if size is None else size
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    words = text.split()
    if not words:
        return []

    step = max(1, size - overlap)
    chunks: list[Chunk] = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        if not window:
            break
        chunks.append(Chunk(id=f"{doc_id}::{len(chunks)}", doc_id=doc_id, text=" ".join(window)))
        if start + size >= len(words):
            break  # the window already reached the end; avoid a trailing dup
    return chunks
