"""Tests for the context-packing behaviour of build_prompt.

The failure these guard against: the prompt builder used to hard-slice the
joined context to a char budget, dropping the tail (lowest-ranked passages,
which can hold the answer) with no signal to the caller. The contract now is:
pack whole passages to fit, never cut one mid-text, and report every id left
out. No API key and no network are needed here.
"""

from __future__ import annotations

from app import config
from app.chunk import Chunk
from app.generate import build_prompt
from app.retrieve import Hit


def _hit(chunk_id: str, text: str, rank: int) -> Hit:
    return Hit(Chunk(id=chunk_id, doc_id=chunk_id.split("::")[0], text=text), score=1.0 - rank * 0.1, rank=rank)


def _big(chars: int, token: str = "x") -> str:
    return token * chars


def test_answer_over_budget_is_packed_in_or_reported(monkeypatch):
    # Four bulky decoys plus a short answer chunk ranked last, joined length
    # over budget. The answer must not silently vanish: it is either present in
    # the prompt or named in dropped_ids.
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 6000)
    filler = _big(1800)
    hits = [_hit(f"expenses::{i}", filler, i) for i in range(4)]
    answer_id = "expenses::answer"
    hits.append(_hit(answer_id, "The mileage rate is 67 cents per mile.", 4))

    prompt, dropped_ids = build_prompt("rate?", hits)

    present = answer_id in prompt
    reported = answer_id in dropped_ids
    assert present or reported, "answer chunk was neither packed in nor reported dropped"
    assert not (present and reported), "answer chunk cannot be both kept and dropped"


def test_over_budget_reports_dropped_ids(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 3000)
    hits = [_hit(f"doc::{i}", _big(2000), i) for i in range(3)]

    prompt, dropped_ids = build_prompt("q?", hits)

    assert dropped_ids, "over-budget context must report dropped ids"
    # Every dropped id belongs to a real hit and is absent from the prompt.
    for dropped in dropped_ids:
        assert f"[{dropped}]" not in prompt


def test_no_passage_is_cut_mid_text(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 3000)
    texts = {f"doc::{i}": _big(2000, token=chr(ord("a") + i)) for i in range(3)}
    hits = [_hit(cid, txt, i) for i, (cid, txt) in enumerate(texts.items())]

    prompt, dropped_ids = build_prompt("q?", hits)

    # Each chunk is either fully present (verbatim block) or fully dropped:
    # no partial text ever appears.
    for cid, txt in texts.items():
        block = f"[{cid}] {txt}"
        if cid in dropped_ids:
            assert txt not in prompt, f"{cid} reported dropped but its text leaked in"
        else:
            assert block in prompt, f"{cid} kept but not present verbatim (cut mid-text?)"


def test_within_budget_drops_nothing(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 6000)
    hits = [_hit(f"doc::{i}", f"short passage number {i}", i) for i in range(3)]

    prompt, dropped_ids = build_prompt("q?", hits)

    assert dropped_ids == []
    for h in hits:
        assert f"[{h.chunk.id}] {h.chunk.text}" in prompt


def test_return_type_is_prompt_and_dropped_list(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 6000)
    result = build_prompt("q?", [_hit("doc::0", "hello", 0)])
    assert isinstance(result, tuple) and len(result) == 2
    prompt, dropped_ids = result
    assert isinstance(prompt, str)
    assert isinstance(dropped_ids, list)
    assert "Question: q?" in prompt
