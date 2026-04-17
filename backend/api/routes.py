"""HTTP routes: /chat, /healthz, /readyz."""
import asyncio
import logging
import os
from urllib.parse import urlparse

import requests
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from backend.rag_chatbot import chat as rag_chat

from .adapters import docs_to_sources, history_to_tuples, strip_source_links
from .auth import require_api_key
from .schemas import ChatRequest, ChatResponse, HealthResponse, ReadinessResponse

logger = logging.getLogger("fai_chat_api")
router = APIRouter()

CHAT_TIMEOUT_S = float(os.getenv("CHAT_TIMEOUT_S", "75"))
API_VERSION = os.getenv("API_VERSION", "0.1.0")
READINESS_PROBE_TIMEOUT = 2.0


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(require_api_key)],
)
async def chat_endpoint(req: ChatRequest, request: Request) -> ChatResponse:
    rid = getattr(request.state, "rid", "-")
    try:
        history_tuples = history_to_tuples(req.history)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Neplatná historie: {exc}")

    try:
        answer, docs = await asyncio.wait_for(
            asyncio.to_thread(rag_chat, req.query, None, history_tuples),
            timeout=CHAT_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        logger.warning("chat timeout rid=%s query_len=%d", rid, len(req.query))
        raise HTTPException(status_code=504, detail="Chatbot neodpověděl včas.")
    except Exception:
        logger.exception("chat failed rid=%s", rid)
        raise HTTPException(status_code=502, detail="Interní chyba chatbota.")

    return ChatResponse(
        answer=strip_source_links(answer),
        sources=docs_to_sources(docs),
    )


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
