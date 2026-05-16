"""HTTP routes: /chat (NDJSON streaming), /healthz, /readyz."""
import asyncio
import json
import logging
import os
import time
from urllib.parse import urlparse

import requests
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from backend.rag_chatbot import chat_stream, MAX_HISTORY
from backend.faq_cache import lookup_faq, stream_faq_hit
from backend.search import search_documents

from .adapters import docs_to_sources, history_to_tuples
from .auth import require_api_key
from .schemas import ChatRequest, ChatResponse, HealthResponse, ReadinessResponse

logger = logging.getLogger("fai_chat_api")
router = APIRouter()

API_VERSION = os.getenv("API_VERSION", "0.1.0")
READINESS_PROBE_TIMEOUT = 2.0
FIRST_TOKEN_TIMEOUT_S = float(os.getenv("CHAT_FIRST_TOKEN_TIMEOUT_S", "35"))
INACTIVITY_TIMEOUT_S = float(os.getenv("CHAT_INACTIVITY_TIMEOUT_S", "30"))

# End-of-stream sentinel from worker thread to async consumer.
_STREAM_END = object()


@router.post(
    "/chat",
    dependencies=[Depends(require_api_key)],
)
async def chat_endpoint(req: ChatRequest, request: Request) -> StreamingResponse:
    """NDJSON streaming endpoint; one JSON object per line."""
    rid = getattr(request.state, "rid", "-")
    try:
        history_tuples = history_to_tuples(req.history)[-MAX_HISTORY:]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Neplatná historie: {exc}")

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def producer() -> None:
        try:
            if not history_tuples:
                decision = lookup_faq(req.query)
                if decision["hit"]:
                    for event_type, payload in stream_faq_hit(decision["payload"]):
                        loop.call_soon_threadsafe(queue.put_nowait, (event_type, payload))
                    return
                # miss: pre-retrieve with shared dense_vec, then full RAG
                docs = search_documents(req.query, dense_vec=decision["dense_vec"])
                for event_type, payload in chat_stream(req.query, history_tuples, documents=docs):
                    loop.call_soon_threadsafe(queue.put_nowait, (event_type, payload))
            else:
                # multi-turn: full RAG path (follow-ups may need _reformulate_followup)
                for event_type, payload in chat_stream(req.query, history_tuples):
                    loop.call_soon_threadsafe(queue.put_nowait, (event_type, payload))
        except Exception as e:
            logger.exception("chat producer crashed rid=%s", rid)
            loop.call_soon_threadsafe(queue.put_nowait, ('error', str(e)))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _STREAM_END)

    async def ndjson_stream():
        worker = asyncio.create_task(asyncio.to_thread(producer))
        t0 = time.perf_counter()
        first_token_logged = False
        timeout = FIRST_TOKEN_TIMEOUT_S
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    phase = "first_token" if not first_token_logged else "inactivity"
                    logger.warning("chat stream %s timeout rid=%s after %.1fs",
                                   phase, rid, timeout)
                    yield (json.dumps({
                        "type": "error",
                        "message": f"Chatbot neodpověděl včas ({phase}).",
                    }) + "\n").encode()
                    return

                if item is _STREAM_END:
                    return

                event_type, payload = item

                if event_type == 'token':
                    if not first_token_logged:
                        dt_ms = int((time.perf_counter() - t0) * 1000)
                        logger.info("first_token rid=%s dt_ms=%d", rid, dt_ms)
                        first_token_logged = True
                        timeout = INACTIVITY_TIMEOUT_S
                    yield (json.dumps({"type": "token", "text": payload}) + "\n").encode()
                elif event_type == 'hedge':
                    # Pre-LLM banner; does NOT flip first_token timeout — caller
                    # must keep waiting for the actual model output.
                    yield (json.dumps({"type": "hedge", "text": payload}) + "\n").encode()
                elif event_type == 'sources':
                    yield (json.dumps({
                        "type": "sources",
                        "sources": [s.model_dump() for s in docs_to_sources(payload)],
                    }) + "\n").encode()
                elif event_type == 'rephrasings':
                    yield (json.dumps({
                        "type": "rephrasings",
                        "items": list(payload),
                    }) + "\n").encode()
                elif event_type == 'done':
                    yield (json.dumps({"type": "done"}) + "\n").encode()
                elif event_type == 'error':
                    yield (json.dumps({"type": "error", "message": payload}) + "\n").encode()
        finally:
            if not worker.done():
                worker.cancel()

    return StreamingResponse(ndjson_stream(), media_type="application/x-ndjson")


@router.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    return HealthResponse(status="ok", version=API_VERSION)


def _ping(url: str) -> bool:
    try:
        r = requests.get(url, timeout=READINESS_PROBE_TIMEOUT)
        return r.status_code < 500
    except Exception:
        return False


def _bge_base() -> str:
    raw = os.getenv("BGE_M3_API_URL", "")
    if not raw:
        from backend.constants import BGE_M3_API_URL_DEFAULT
        raw = BGE_M3_API_URL_DEFAULT
    p = urlparse(raw)
    return f"{p.scheme}://{p.netloc}"


@router.get("/readyz", response_model=ReadinessResponse)
async def readyz() -> JSONResponse:
    qdrant_url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
    ollama_base = f"{urlparse(ollama_url).scheme}://{urlparse(ollama_url).netloc}"

    checks = await asyncio.gather(
        asyncio.to_thread(_ping, f"{qdrant_url.rstrip('/')}/collections"),
        asyncio.to_thread(_ping, f"{_bge_base()}/health"),
        asyncio.to_thread(_ping, f"{ollama_base}/api/tags"),
    )
    body = ReadinessResponse(qdrant=checks[0], bge=checks[1], ollama=checks[2])
    status = 200 if all(checks) else 503
    return JSONResponse(content=body.model_dump(), status_code=status)
