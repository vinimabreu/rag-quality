"""Optional tracing for the RAG pipeline.

Everything here is a no-op unless BOTH conditions hold:

    1. the ``sentry-sdk`` package is installed, and
    2. the ``SENTRY_DSN`` environment variable is set.

The import is guarded, so the repo never hard-depends on sentry-sdk and the
core pipeline (retrieval, evaluation, abstention) keeps running with nothing
installed. When tracing is off, ``span(...)`` yields a stub whose methods do
nothing, so call sites stay identical whether or not observability is enabled.

Enable it:

    pip install sentry-sdk
    export SENTRY_DSN="https://...ingest.sentry.io/..."

Then run any query; the spans below are emitted to your Sentry project.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

try:
    import sentry_sdk

    _HAVE_SDK = True
except ImportError:  # pragma: no cover - exercised only without the SDK
    sentry_sdk = None  # type: ignore[assignment]
    _HAVE_SDK = False

_INITIALIZED = False


def enabled() -> bool:
    """True only when the SDK is importable and a DSN is configured."""
    return _HAVE_SDK and bool(os.environ.get("SENTRY_DSN"))


def init() -> bool:
    """Initialise Sentry once, lazily. Safe to call repeatedly and safe to call
    when tracing is off (it just returns False). Returns whether tracing is on."""
    global _INITIALIZED
    if not enabled():
        return False
    if not _INITIALIZED:
        sentry_sdk.init(  # type: ignore[union-attr]
            dsn=os.environ["SENTRY_DSN"],
            traces_sample_rate=1.0,
            # Sending PII is opt-in; queries can be sensitive.
            send_default_pii=False,
        )
        _INITIALIZED = True
    return True


class _NullSpan:
    """Stand-in span used when tracing is off. Every method is a no-op so call
    sites never branch on whether Sentry is enabled."""

    def set_data(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def set_measurement(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def set_tag(self, *_args: Any, **_kwargs: Any) -> None:
        pass


@contextmanager
def span(op: str, description: str | None = None) -> Iterator[Any]:
    """Yield a real Sentry span when tracing is on, else a silent stub."""
    if not init():
        yield _NullSpan()
        return
    with sentry_sdk.start_span(op=op, description=description) as real_span:  # type: ignore[union-attr]
        yield real_span


def report_dropped_context(dropped_ids: list[str], truncated_chars: int) -> None:
    """Surface an input-truncation event at warning level. No-op when off.

    This is the observability counterpart to the in-answer warning: when the
    prompt builder had to drop passages, a wrong answer downstream should be
    traceable to that decision, not a mystery."""
    if not init():
        return
    sentry_sdk.add_breadcrumb(  # type: ignore[union-attr]
        category="rag.build_prompt",
        level="warning",
        message=f"dropped {len(dropped_ids)} passage(s) from context",
        data={"dropped_ids": dropped_ids, "truncated_chars": truncated_chars},
    )
    sentry_sdk.capture_message(  # type: ignore[union-attr]
        f"context truncated: {len(dropped_ids)} passage(s) dropped", level="warning"
    )
