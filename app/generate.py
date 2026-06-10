"""Grounded answer generation with Claude, with abstention when unsupported.

The model is instructed to answer only from the retrieved passages, cite the
passage ids it used, and say so plainly when the answer is not present. That
abstention is the difference between a RAG you can trust and one that
confabulates when retrieval comes up empty.

    pip install anthropic
    export ANTHROPIC_API_KEY=...
"""

from __future__ import annotations

from . import config
from .retrieve import Hit

ABSTENTION = "I could not find this in the provided documents."

_SYSTEM = (
    "You answer strictly from the provided context passages. "
    "Cite the passage ids you used in square brackets, like [vacation-policy::0]. "
    f'If the context does not contain the answer, reply exactly: "{ABSTENTION}" '
    "Do not use outside knowledge and do not guess."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{h.chunk.id}] {h.chunk.text}" for h in hits]
    context = "\n\n".join(blocks)[: config.MAX_CONTEXT_CHARS]
    return f"Context passages:\n{context}\n\nQuestion: {question}\n\nAnswer:"


class Generator:
    def __init__(self, model: str | None = None) -> None:
        import anthropic  # lazy: only needed when generating

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or config.ANTHROPIC_MODEL

    def answer(self, question: str, hits: list[Hit]) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=_SYSTEM,
            messages=[{"role": "user", "content": build_prompt(question, hits)}],
        )
        text = "".join(block.text for block in message.content if block.type == "text").strip()
        if not text:
            # No text blocks (e.g. a refusal): never return a silent blank.
            return ABSTENTION
        if message.stop_reason == "max_tokens":
            # A cut-off answer can lose its closing citations; say so.
            text += "\n[warning: answer truncated at the token limit]"
        return text
