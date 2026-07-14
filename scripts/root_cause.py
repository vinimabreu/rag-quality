"""Localize a RAG context-loss bug from a Sentry trace, using Gemini.

Given a Sentry trace exported as JSON and the source files that ran, this asks
Gemini to point at the exact line where retrieved context is lost, explain the
mechanism, and say whether the loss is signalled to the caller.

It is env-gated: set GOOGLE_API_KEY or GEMINI_API_KEY. With no key it prints a
clear message and exits non-zero; it never runs against a live model silently.

    pip install google-genai
    export GEMINI_API_KEY=...
    python scripts/root_cause.py --trace trace.json \\
        app/generate.py app/rag.py app/retrieve.py

The prompt below is paste-ready if you would rather run it by hand.
"""

from __future__ import annotations

import argparse
import os
import sys

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-pro")

PROMPT = (
    "You are debugging a RAG pipeline that returned a wrong answer. Here is a "
    "Sentry trace and the relevant source. The retrieval span shows the correct "
    "passage was retrieved, but the final answer is wrong. Localize the exact "
    "line where the retrieved context is lost, explain the mechanism, and note "
    "whether the loss is signalled to the caller. Then propose a minimal fix."
)


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _api_key() -> str | None:
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")


def build_request(trace_path: str, source_paths: list[str]) -> str:
    parts = [PROMPT, "", "=== SENTRY TRACE (JSON) ===", _read(trace_path)]
    for path in source_paths:
        parts += ["", f"=== SOURCE: {path} ===", _read(path)]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gemini root-cause on a Sentry trace.")
    parser.add_argument("--trace", required=True, help="path to the Sentry trace JSON")
    parser.add_argument("sources", nargs="+", help="source files that ran on the request")
    parser.add_argument("--print-prompt", action="store_true", help="print the assembled prompt and exit, no API call")
    args = parser.parse_args(argv)

    try:
        request = build_request(args.trace, args.sources)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.print_prompt:
        print(request)
        return 0

    key = _api_key()
    if not key:
        print(
            "error: no API key found. Set GOOGLE_API_KEY or GEMINI_API_KEY, or "
            "re-run with --print-prompt to get the paste-ready prompt.",
            file=sys.stderr,
        )
        return 1

    try:
        from google import genai
    except ImportError:
        print("error: google-genai is not installed (pip install google-genai)", file=sys.stderr)
        return 1

    client = genai.Client(api_key=key)
    response = client.models.generate_content(model=MODEL, contents=request)
    print(response.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
