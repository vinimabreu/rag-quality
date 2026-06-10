"""Dense semantic embeddings via model2vec (static, CPU-only, no torch).

model2vec embeddings are a lookup plus pooling, so encoding is fast and needs
no GPU. Vectors are L2-normalized, which makes a dot product equal to cosine
similarity downstream.
"""

from __future__ import annotations

import numpy as np

from . import config


class DenseEmbedder:
    def __init__(self, model_name: str | None = None) -> None:
        from model2vec import StaticModel  # lazy import keeps startup light

        self.model = StaticModel.from_pretrained(model_name or config.EMBED_MODEL)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(self.model.encode(list(texts)), dtype=np.float32)
        return _l2_normalize(vectors)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
