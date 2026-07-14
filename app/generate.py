"""Grounded answer generation with Claude, with abstention when unsupported.

The model is instructed to answer only from the retrieved passages, cite the
passage ids it used, and say so plainly when the answer is not present. That
abstention is the difference between a RAG you can trust and one that
confabulates when retrieval comes up empty.

    pip install anthropic
    export ANTHROPIC_API_KEY=...
"""

from __future__ import annotations

import logging

from . import config, observability
from .retrieve import Hit

log = logging.getLogger(__name__)

ABSTENTION = "I could not find this in the provided documents."

_SYSTEM = (
    "You answer strictly from the provided context passages. "
    "Cite the passage ids you used in square brackets, like [vacation-policy::0]. "
    f'If the context does not contain the answer, reply exactly: "{ABSTENTION}" '
    "Do not use outside knowledge and do not guess."
)


def build_prompt(question: str, hits: list[Hit]) -> tuple[str, list[str]]:
    """Assemble the context prompt, packing whole passages to fit the budget.

    Passages are added in rank order until the next one would exceed
    ``config.MAX_CONTEXT_CHARS``. A passage is never cut mid-text: it is either
    included whole or dropped whole, and every dropped chunk id is returned so
    the caller can announce the loss instead of shipping a prompt that is
    silently missing the answer.

    Returns ``(prompt, dropped_ids)`` where ``dropped_ids`` lists the chunk ids
    left out for lack of room, lowest-ranked first.

    The budget here is measured in characters, which is cheap and dependency
    free. The stronger version measures the real token budget of the target
    model (so a passage of wide unicode or many short tokens is accounted for
    exactly); that is deliberately out of scope for this fix.
    """
    separator = "\n\n"
    budget = config.MAX_CONTEXT_CHARS
    blocks = [f"[{hit.chunk.id}] {hit.chunk.text}" for hit in hits]
    total_context_chars = len(separator.join(blocks))

    kept: list[str] = []
    dropped_ids: list[str] = []
    used = 0

    for hit, block in zip(hits, blocks):
        extra = len(block) + (len(separator) if kept else 0)
        if used + extra <= budget:
            kept.append(block)
            used += extra
        else:
            dropped_ids.append(hit.chunk.id)

    if dropped_ids:
        log.warning(
            "context truncated: %d passage(s) dropped to fit %d-char budget: %s",
            len(dropped_ids),
            budget,
            ", ".join(dropped_ids),
        )

    with observability.span("rag.build_prompt", "assemble context prompt") as sp:
        sp.set_data("n_hits", len(hits))
        sp.set_data("total_context_chars", total_context_chars)
        sp.set_data("max_context_chars", budget)
        sp.set_data("n_dropped", len(dropped_ids))
        sp.set_data("dropped_ids", dropped_ids)
        sp.set_measurement("context.truncated_chars", max(0, total_context_chars - budget))
        if dropped_ids:
            observability.report_dropped_context(
                dropped_ids, max(0, total_context_chars - budget)
            )

    context = separator.join(kept)
    prompt = f"Context passages:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    return prompt, dropped_ids


class Generator:
    def __init__(self, model: str | None = None) -> None:
        import anthropic  # lazy: only needed when generating

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or config.ANTHROPIC_MODEL

    def answer(self, question: str, hits: list[Hit]) -> str:
        prompt, dropped_ids = build_prompt(question, hits)
        with observability.span("rag.generate", "call the LLM") as sp:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            usage = getattr(message, "usage", None)
            if usage is not None:
                sp.set_data("input_tokens", getattr(usage, "input_tokens", None))
                sp.set_data("output_tokens", getattr(usage, "output_tokens", None))
            sp.set_data("stop_reason", message.stop_reason)
        text = "".join(block.text for block in message.content if block.type == "text").strip()
        if not text:
            # No text blocks (e.g. a refusal): never return a silent blank.
            return ABSTENTION
        if dropped_ids:
            # Input truncation is as dangerous as output truncation: the dropped
            # passage can be the one that held the answer. Announce it, the same
            # way the output-limit warning below does, instead of staying silent.
            note = ", ".join(dropped_ids)
            text += f"\n[warning: {len(dropped_ids)} passage(s) dropped from context: {note}]"
        if message.stop_reason == "max_tokens":
            # A cut-off answer can lose its closing citations; say so.
            text += "\n[warning: answer truncated at the token limit]"
        return text
