# rag-quality

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Embeddings](https://img.shields.io/badge/Embeddings-model2vec-4f46e5)
![Retrieval](https://img.shields.io/badge/Retrieval-BM25%20%2B%20Dense%20%2B%20RRF-2EAD33)
![LLM](https://img.shields.io/badge/LLM-Claude-D97757)
![License](https://img.shields.io/badge/License-MIT-green)

A retrieval-augmented generation pipeline built around a simple idea: **do not
assume which retriever is best, measure it.** It ships three interchangeable
retrievers (BM25, dense embeddings, and a hybrid fusion), an evaluation harness
that scores them on a labelled question set, and a generation step that cites
its sources and refuses to answer when the documents do not support one.

![Architecture](docs/architecture.png)

## Why it is built this way

Most RAG tutorials pick one retriever and hope. In practice the right choice
depends on your corpus: dense embeddings win on paraphrase and synonyms, BM25
wins on exact identifiers (model codes, SKUs, error numbers), and which effect
dominates is an empirical question. So the retriever is a swappable backend and
the project treats retrieval quality as something you measure, not assert.

The core (retrieval, evaluation, and the abstention gate) runs with no API key
and no GPU. Claude is only needed for the final written answer.

## The evaluation

`python -m app.main eval` scores all three retrievers on the bundled gold set
(25 questions over a 17-document corpus; the documents are short, so each is a
single passage). These are real numbers from this repo, saved in
[`data/eval_results.json`](data/eval_results.json):

| mode | hit@5 | MRR | recall@5 |
|------|------:|----:|---------:|
| sparse (BM25) | 0.960 | 0.853 | 0.960 |
| dense (model2vec) | 1.000 | 0.950 | 1.000 |
| hybrid (RRF) | 1.000 | 0.921 | 1.000 |

The honest takeaway: **on this small, clean corpus the dense retriever wins**,
and the hybrid matches its coverage with a slightly lower MRR. That is the whole
point. The static embeddings turned out strong here, so hybrid is not a free
win. Hybrid earns its place on noisier corpora and on queries dominated by
exact identifiers, where dense retrieval degrades and BM25 carries the result.
The harness is how you find out which case you are in, instead of guessing.

## Retrieval modes

| mode | how it ranks | strong on |
|------|--------------|-----------|
| `sparse` | Okapi BM25 over tokens | exact terms: model codes, SKUs, error numbers |
| `dense` | cosine over model2vec embeddings | paraphrase, synonyms, fuzzy wording |
| `hybrid` | Reciprocal Rank Fusion of the two | a safe default when you do not yet know which retriever your corpus favors |

RRF fuses by rank, not by score, so the very different BM25 and cosine scales
never need normalizing.

## Grounded answers with abstention

The answer step does two things a bare LLM call does not:

- **Cites sources.** Every answer references the passage ids it used.
- **Abstains when unsupported.** Before calling the model, it checks retrieval
  confidence (the best cosine over the corpus). Below a calibrated threshold the
  question is treated as out of scope and refused, with no model call. This
  stops the classic failure where a model invents an answer because retrieval
  came back empty, and it costs zero tokens.

```
$ python -m app.main ask "What is the capital of France?"
confidence: 0.065
I could not find this in the provided documents.
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# the grounded-answer step also needs:  export ANTHROPIC_API_KEY=...
```

## Run

```bash
# compare the three retrievers on the gold set
python -m app.main eval

# inspect what a retriever returns (no key needed)
python -m app.main search "warranty period of the RX-500" --mode hybrid

# grounded, cited answer (uses Claude); abstains when out of scope
python -m app.main ask "How long is the RX-500 warranty?"
```

Point it at your own data with `--corpus` and `--gold`: the corpus is a list of
`{"id", "text"}` and the gold set a list of `{"question", "relevant_doc_ids"}`.

```bash
python -m app.main eval --corpus my/corpus.json --gold my/gold.json
```

## Project layout

| File | Job |
|------|-----|
| `app/chunk.py` | documents into overlapping word-window chunks |
| `app/embed.py` | dense embeddings via model2vec (CPU, no torch) |
| `app/sparse.py` | BM25 lexical index |
| `app/store.py` | holds chunks, dense matrix, and the BM25 index |
| `app/retrieve.py` | sparse / dense / hybrid retrieval and RRF |
| `app/generate.py` | grounded answer with citations and abstention |
| `app/rag.py` | ingest, retrieve, confidence gate, answer |
| `app/main.py` | the CLI |
| `app/observability.py` | optional Sentry spans, off unless a DSN is set |
| `eval/harness.py` | hit@k, MRR, recall@k across the three modes |
| `scripts/root_cause.py` | localize a context-loss bug from a Sentry trace via Gemini |
| `tests/` | pytest suite (no API key, no network) |

## Tracing (optional)

Every stage that decides what the model sees is instrumented, so a wrong answer
can be traced to the decision that caused it. Tracing is off by default and adds
no dependency: it turns on only when `sentry-sdk` is installed and `SENTRY_DSN`
is set, and otherwise every span is a silent no-op.

```bash
pip install sentry-sdk
export SENTRY_DSN="https://...ingest.sentry.io/..."
python -m app.main ask "How long is the RX-500 warranty?"
```

The spans are `rag.answer` (query, mode, confidence, abstained), `rag.retrieve`
(n_hits, top_score, hit_ids), `rag.build_prompt` (total vs max context chars,
n_dropped, dropped_ids, a `context.truncated_chars` measurement, and a
warning-level event when anything is dropped), and `rag.generate` (token counts
and stop_reason). The `build_prompt` span is what makes context truncation
visible instead of silent.

When a trace shows a truncated request that produced a wrong answer, hand the
exported trace and the source to Gemini to localize it:

```bash
pip install google-genai
export GEMINI_API_KEY=...
python scripts/root_cause.py --trace trace.json app/generate.py app/rag.py
# or, with no key, print the paste-ready prompt:
python scripts/root_cause.py --print-prompt --trace trace.json app/generate.py
```

## Tests

```bash
pip install pytest
python -m pytest
```

## Design choices worth noticing

- **Retrieval quality is measured, not asserted.** The eval harness is the
  centerpiece. Swapping the corpus and rerunning is the intended workflow.
- **The core runs offline and key-free.** Static embeddings plus BM25 mean the
  retrieval and the whole eval run on CPU with no account. The LLM is optional.
- **Abstention is a gate, not a hope.** Out-of-scope questions are refused from
  the retrieval signal before any model call.
- **RRF over score-mixing.** Fusing by rank avoids the fragile business of
  normalizing two incomparable score scales.
