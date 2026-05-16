"""FAQ semantic cache: routing + streaming for canned answers."""
import logging
import re
import time

from backend.constants import (
    FAQ_COLLECTION_NAME,
    FAQ_SIMILARITY_THRESHOLD,
    FAQ_TOP1_TOP2_MARGIN,
    FAQ_STREAM_CHUNK_CHARS,
    FAQ_STREAM_DELAY_MS,
)

_logger = logging.getLogger("fai_chat_api.faq")
_WORD_RE = re.compile(r"\S+\s*")
_MARGIN_EPS = 1e-9  # IEEE 754 tolerance for float subtraction at the margin boundary


def _check_faq_hit(top1_score: float | None, top2_score: float | None) -> bool:
    """True iff top1 clears threshold AND beats top2 by required margin."""
    if top1_score is None or top1_score < FAQ_SIMILARITY_THRESHOLD:
        return False
    if top2_score is None:
        return True
    return (top1_score - top2_score) >= FAQ_TOP1_TOP2_MARGIN - _MARGIN_EPS


def _chunk_markdown(text: str):
    """Yield ('token', chunk) ~FAQ_STREAM_CHUNK_CHARS each, splitting only on
    whitespace boundaries — never inside a markdown token like [label](url)."""
    if not text:
        return
    tokens = _WORD_RE.findall(text)
    buf = ""
    for tok in tokens:
        if buf and len(buf) + len(tok) > FAQ_STREAM_CHUNK_CHARS:
            yield ("token", buf)
            if FAQ_STREAM_DELAY_MS:
                time.sleep(FAQ_STREAM_DELAY_MS / 1000.0)
            buf = tok
        else:
            buf += tok
    if buf:
        yield ("token", buf)
