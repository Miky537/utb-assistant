"""FastAPI entry point. Run with:
    uvicorn backend.api.main:app --host 127.0.0.1 --port 8080
"""
import asyncio
import hashlib
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded
    from slowapi.util import get_remote_address
    _SLOWAPI_AVAILABLE = True
except ImportError:
    _SLOWAPI_AVAILABLE = False

from .routes import router

LOG_QUERIES = os.getenv("LOG_QUERIES", "false").lower() == "true"
RATE_LIMIT_CHAT = os.getenv("RATE_LIMIT_CHAT", "30/minute")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s %(message)s',
)
logger = logging.getLogger("fai_chat_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Full-pipeline warmup runs in the background. /healthz answers immediately;
    the first real /chat tolerates the cold TTFT (qwen3:14b cold-load ~70 s).
    Blocking the lifespan on warmup used to trip systemd / start_services.sh
    health-check timeouts (~140 s startup vs. 120 s probe window)."""
    app.state.warmup_done = False

    async def _warmup() -> None:
        try:
            from backend.rag_chatbot import chat_stream
            from backend.intent import expand_query, rewrite_query
            t0 = time.perf_counter()

            def _run() -> tuple[float | None, int]:
                # Pre-warm the /api/generate path (expand_query + rewrite_query)
                # before the first /chat. Without this the first real user
                # query pays an Ollama KV cache reallocation when intent.py
                # calls /api/generate for the first time, even though the chat
                # path itself was warm. See 2026-04-22 KV cache fix.
                expand_query("FAI přijímací řízení")
                rewrite_query("FAI přijímací řízení")

                ttft: float | None = None
                count = 0
                for event_type, _ in chat_stream("FAI přijímací řízení"):
                    if event_type == 'token':
                        count += 1
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                    elif event_type == 'done':
                        break
                return ttft, count

            ttft, total_tokens = await asyncio.to_thread(_run)
            total_ms = int((time.perf_counter() - t0) * 1000)
            if ttft is None:
                logger.warning("warmup chat_stream produced no tokens total_ms=%d", total_ms)
            else:
                logger.info("warmup chat_stream ttft_ms=%d tokens=%d total_ms=%d",
                            int(ttft * 1000), total_tokens, total_ms)
        except Exception:
            logger.exception("warmup failed (API still accepts requests)")
        finally:
            app.state.warmup_done = True

    task = asyncio.create_task(_warmup())
    try:
        yield
    finally:
        if not task.done():
            task.cancel()


app = FastAPI(title="FAI Chat API", version=os.getenv("API_VERSION", "0.1.0"), lifespan=lifespan)

if _SLOWAPI_AVAILABLE:
    limiter = Limiter(key_func=get_remote_address, default_limits=[RATE_LIMIT_CHAT])
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.middleware("http")
async def request_id_and_log(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.rid = rid
    t0 = time.perf_counter()
    ip = request.client.host if request.client else "-"
    ip_hash = hashlib.sha256(ip.encode()).hexdigest()[:12]

    try:
        response = await call_next(request)
    except Exception:
        logger.exception("unhandled rid=%s path=%s ip=%s", rid, request.url.path, ip_hash)
        return JSONResponse(
            {"detail": "Interní chyba chatbota."},
            status_code=500,
            headers={"x-request-id": rid},
        )

    dt_ms = int((time.perf_counter() - t0) * 1000)
    response.headers["x-request-id"] = rid
    logger.info(
        "req rid=%s m=%s p=%s s=%d dt=%dms ip=%s ua=%s",
        rid, request.method, request.url.path, response.status_code, dt_ms,
        ip_hash, (request.headers.get("user-agent") or "-")[:80],
    )
    return response


app.include_router(router)


@app.get("/")
async def root() -> dict:
    return {"service": "FAI Chat API", "version": app.version}
