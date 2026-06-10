"""CLI for rag-quality.

    python -m app.main eval                       # compare sparse / dense / hybrid
    python -m app.main search "RX-500 warranty"   # show retrieved passages
    python -m app.main ask "How long is the RX-500 warranty?"   # grounded answer
"""

from __future__ import annotations

import argparse
import json
import os

from app import config
from app.rag import RAG

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_CORPUS = os.path.join(DATA, "corpus.json")
DEFAULT_GOLD = os.path.join(DATA, "gold.json")


def _load(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _build_rag(corpus_path: str) -> RAG:
    rag = RAG()
    rag.ingest((d["id"], d["text"]) for d in _load(corpus_path))
    return rag


def cmd_eval(args: argparse.Namespace) -> int:
    from eval.harness import evaluate

    rag = _build_rag(args.corpus)
    results = evaluate(rag, _load(args.gold), k=args.k)

    cols = [f"hit@{args.k}", "mrr", f"recall@{args.k}"]
    print(f"{'mode':<8}" + "".join(f"{c:>11}" for c in cols))
    for mode, scores in results.items():
        print(f"{mode:<8}" + "".join(f"{scores[c]:>11.3f}" for c in cols))

    best = max(results, key=lambda m: results[m][f"hit@{args.k}"])
    print(f"\nbest hit@{args.k}: {best}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    rag = _build_rag(args.corpus)
    for hit in rag.search(args.query, mode=args.mode, top_k=args.k):
        print(f"  {hit.rank + 1}. [{hit.chunk.id}]  score={hit.score:.4f}")
        print(f"     {hit.chunk.text[:140]}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    rag = _build_rag(args.corpus)
    try:
        answer, hits, confidence = rag.answer(args.query, mode=args.mode, top_k=args.k)
        print(f"confidence: {confidence:.3f}")
        print(answer)
    except Exception as exc:
        # Generation failed (missing SDK/key, or an API error). Retrieval and
        # the abstention gate still work, so report the real reason and show
        # the confidence and retrieved context instead of dying.
        confidence = rag.confidence(args.query)
        print(f"confidence: {confidence:.3f}")
        if isinstance(exc, ImportError):
            reason = "the anthropic package is not installed (pip install anthropic)"
        elif type(exc).__name__ == "AuthenticationError" or "auth" in str(exc).lower():
            reason = "no valid ANTHROPIC_API_KEY in the environment"
        else:
            reason = f"{type(exc).__name__}: {exc}"
        print(f"(grounded answer unavailable: {reason})")
        for hit in rag.search(args.query, mode=args.mode, top_k=args.k):
            print(f"  [{hit.chunk.id}] {hit.chunk.text[:120]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    # Shared flags live on a parent parser so they are accepted after the
    # subcommand too ("search ... --corpus X") and show up in each one's help.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--corpus", default=DEFAULT_CORPUS, help="path to corpus JSON")
    common.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)

    parser = argparse.ArgumentParser(prog="rag-quality", description="Hybrid-retrieval RAG with an eval harness.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", parents=[common], help="compare sparse / dense / hybrid on the gold set")
    p_eval.add_argument("--gold", default=DEFAULT_GOLD)
    p_eval.set_defaults(func=cmd_eval)

    p_search = sub.add_parser("search", parents=[common], help="show retrieved passages")
    p_search.add_argument("query")
    p_search.add_argument("--mode", choices=["sparse", "dense", "hybrid"], default="hybrid")
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", parents=[common], help="grounded answer (needs ANTHROPIC_API_KEY)")
    p_ask.add_argument("query")
    p_ask.add_argument("--mode", choices=["sparse", "dense", "hybrid"], default="hybrid")
    p_ask.set_defaults(func=cmd_ask)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        import sys

        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
