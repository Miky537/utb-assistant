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
    FAQ_HIT_THINKING_MS,
)
_logger = logging.getLogger("fai_chat_api.faq")
_WORD_RE = re.compile(r"\S+\s*")
_MARGIN_EPS = 1e-9  # IEEE 754 tolerance for float subtraction at the margin boundary


def _check_faq_hit(
    top1_score: float | None,
    top2_score: float | None,
    top1_id: str | None = None,
    top2_id: str | None = None,
) -> bool:
    """True iff top1 clears threshold AND beats top2 by margin OR top2 is same canonical_id.

    Same canonical_id at top2 means two variants of one FAQ vote together —
    that's high confidence, not ambiguity. Margin only filters cross-FAQ
    competition.
    """
    if top1_score is None or top1_score < FAQ_SIMILARITY_THRESHOLD:
        return False
    if top2_score is None:
        return True
    if top1_id is not None and top1_id == top2_id:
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


def lookup_faq(query: str, _client=None, _embedder=None) -> dict:
    """Embed query, query the cache, return hit/miss + shared dense_vec.

    The dense_vec is returned regardless of hit so the API can forward it to
    search_documents on a miss (saves ~40 ms re-embed). Embeds the RAW query
    text so the vector matches what search_documents would compute itself.
    """
    from backend.config import client as _default_client, embedding_model
    qd = _client or _default_client
    emb = _embedder or embedding_model

    t0 = time.perf_counter()
    dense_vec = emb.encode([query])[0].tolist()
    embed_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    try:
        result = qd.query_points(
            collection_name=FAQ_COLLECTION_NAME,
            query=dense_vec,
            using="dense",
            limit=2,
            with_payload=True,
        )
    except Exception as e:
        _logger.warning(
            "faq_lookup qdrant_error q=%r err=%s — falling through to RAG",
            query[:80], type(e).__name__,
        )
        return {
            "hit": False, "payload": None,
            "top1_score": None, "top2_score": None,
            "dense_vec": dense_vec,
        }
    lookup_ms = (time.perf_counter() - t0) * 1000.0
    points = list(result.points)

    top1 = points[0].score if points else None
    top2 = points[1].score if len(points) >= 2 else None
    top1_id = points[0].payload.get("canonical_id") if points else None
    top2_id = points[1].payload.get("canonical_id") if len(points) >= 2 else None
    hit = _check_faq_hit(top1, top2, top1_id, top2_id)
    payload = points[0].payload if (hit and points) else None

    _logger.info(
        "faq_lookup q=%r hit=%s top1=%s top2=%s canonical_id=%s "
        "embed_ms=%.1f lookup_ms=%.1f",
        query[:80], hit,
        f"{top1:.3f}" if top1 is not None else None,
        f"{top2:.3f}" if top2 is not None else None,
        (payload or {}).get("canonical_id"),
        embed_ms, lookup_ms,
    )

    return {
        "hit": hit, "payload": payload,
        "top1_score": top1, "top2_score": top2,
        "dense_vec": dense_vec,
    }


def _payload_to_sources(payload: dict) -> list[dict]:
    """Convert FAQ payload source_urls into docs_to_sources-compatible dicts."""
    title = payload.get("canonical_question", "FAQ")
    return [
        {"title": title, "url": url, "source": url, "source_type": "web"}
        for url in (payload.get("source_urls") or [])
    ]


def stream_faq_hit(payload: dict):
    """Yield cache-hit event sequence: sources -> tokens -> done."""
    # Pre-stream pause so an instant cache hit doesn't feel jarring vs. the LLM path.
    if FAQ_HIT_THINKING_MS:
        time.sleep(FAQ_HIT_THINKING_MS / 1000.0)
    yield ("sources", _payload_to_sources(payload))
    yield from _chunk_markdown(payload.get("canonical_answer", ""))
    yield ("done", None)
