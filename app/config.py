"""Central settings. No secrets here: the API key comes from the environment."""

import os

# Dense embedding model (model2vec static embeddings: CPU-only, no torch).
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "minishlab/potion-base-8M")

# Chunking, in words. Small docs stay one chunk; longer ones split with overlap
# so a sentence split across a boundary is still recoverable.
CHUNK_SIZE = 90
CHUNK_OVERLAP = 25

# Reciprocal Rank Fusion constant. 60 is the value from the original RRF paper;
# it damps the weight of top ranks so one retriever cannot dominate the fusion.
RRF_K = 60

DEFAULT_TOP_K = 5

# Abstention gate. If the best dense cosine over the corpus is below this, the
# question is treated as out of scope and the answer is refused without calling
# the LLM (no hallucination, no wasted token spend). Calibrated on the sample
# corpus: on-topic questions score >= 0.43, off-topic ones <= 0.19.
ABSTAIN_THRESHOLD = 0.30

# Grounded-answer layer (optional).
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
MAX_CONTEXT_CHARS = 6000
