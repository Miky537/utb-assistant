"""Optional perf instrumentation. Default no-op; opt-in via FAI_TIMING_ENABLED=1.

Used by latency_analysis.py to capture per-stage wall time across
search.py and rag_chatbot.py without touching business logic. Production
code paths only ever call `emit(stage, ms)` (a function call + dict
lookup when disabled).
"""

from __future__ import annotations

import contextvars
import logging
import os
import time

_ENABLED = os.environ.get('FAI_TIMING_ENABLED', '0') == '1'
_logger = logging.getLogger('fai_timing')

# (qidx, variant) — set by the harness for the duration of each measured run.
_run_ctx: contextvars.ContextVar[tuple[int, str] | None] = contextvars.ContextVar(
    'fai_timing_run', default=None,
)


def is_enabled() -> bool:
    return _ENABLED


def set_run(qidx: int, variant: str) -> None:
    _run_ctx.set((qidx, variant))


def reset_run() -> None:
    _run_ctx.set(None)


def emit(stage: str, ms: float) -> None:
    """Log one TIMING line. No-op when FAI_TIMING_ENABLED is not '1'."""
    if not _ENABLED:
        return
    ctx = _run_ctx.get()
    if ctx is None:
        qidx, variant = -1, 'unset'
    else:
        qidx, variant = ctx
    _logger.info("TIMING %s %.3f %d %s", stage, ms, qidx, variant)


class StageTimer:
    """Context manager: `with StageTimer('embed_dense'): …`. No-op when disabled."""

    __slots__ = ('stage', '_t0')

    def __init__(self, stage: str) -> None:
        self.stage = stage
        self._t0: float | None = None

    def __enter__(self) -> 'StageTimer':
        if _ENABLED:
            self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        if _ENABLED and self._t0 is not None:
            emit(self.stage, (time.perf_counter() - self._t0) * 1000.0)
