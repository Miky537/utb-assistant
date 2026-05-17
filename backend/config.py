#!/usr/bin/env python3
"""Shared config, model init, and utilities for the RAG chatbot."""

import functools
import json
import logging
import os
import re
import sys
import time
import unicodedata
import warnings
from pathlib import Path

# Fix Windows console encoding for Unicode output
if sys.platform == "win32" and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", message=".*torch_dtype.*")
warnings.filterwarnings("ignore", message=".*flash_attn.*")
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

import requests

from backend._env import load_env
load_env()

from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models
from qdrant_client.models import FusionQuery, Fusion, Prefetch, SparseVector
from fastembed import SparseTextEmbedding

try:
    import torch
except ImportError:
    torch = None

try:
    import simplemma
    _SIMPLEMMA_AVAILABLE = True
except ImportError:
    simplemma = None
    _SIMPLEMMA_AVAILABLE = False

# =============================================================================
# CONFIGURATION CONSTANTS — defaults from constants.py, env vars override
# =============================================================================

from backend.constants import (
    COLLECTION_NAME      as _DEF_COLLECTION,
    SPARSE_MODEL_NAME    as _DEF_SPARSE,
    RERANKER_MODEL_NAME  as _DEF_RERANKER,
    RERANKER_DTYPE_NAME  as _DEF_RERANKER_DTYPE,
    RERANKER_MAX_LENGTH,
    RERANKER_TEXT_CHARS,
    OLLAMA_DEFAULT_URL,
    OLLAMA_DEFAULT_MODEL,
    TOP_K_RESULTS        as _DEF_TOP_K,
    RERANK_TOP_N         as _DEF_RERANK_TOP_N,
    ADMIN_RERANK_CAP,
    MIN_CE_RELEVANCE     as _DEF_MIN_CE_REL,
    MIN_CE_REJECT        as _DEF_MIN_CE_REJ,
    DENSE_PREFETCH_LIMIT       as _DEF_DENSE_PF,
    SPARSE_PREFETCH_LIMIT      as _DEF_SPARSE_PF,
    ADMIN_WEB_PREFETCH_LIMIT   as _DEF_ADMIN_WEB_PF,
    ADMIN_SPARSE_PREFETCH_LIMIT as _DEF_ADMIN_SPARSE_PF,
    RRF_LIMIT_MULTIPLIER       as _DEF_RRF_MULT,
    CONTACT_PREFETCH_LIMIT     as _DEF_CONTACT_PF,
    CONTACT_RESULT_LIMIT       as _DEF_CONTACT_RL,
    CALENDAR_SOURCE_CAP        as _DEF_CAL_CAP,
    CE_CONTEXT_MARGIN   as _DEF_CE_CTX,
    CE_EXTRA_MARGIN     as _DEF_CE_EXTRA,
    CE_ABS_FLOOR        as _DEF_CE_FLOOR,
    CE_AUTHORITY_FLOOR  as _DEF_CE_AUTH_FLOOR,
    DENSE_VECTOR_SIZE,
    MAX_CONTEXT_CHARS    as _DEF_MAX_CTX_CHARS,
)

QDRANT_URL       = os.getenv("QDRANT_URL")
COLLECTION_NAME  = os.getenv("COLLECTION_NAME",  _DEF_COLLECTION)
SPARSE_MODEL     = os.getenv("SPARSE_MODEL",     _DEF_SPARSE)
OLLAMA_URL       = os.getenv("OLLAMA_URL",       OLLAMA_DEFAULT_URL)
OLLAMA_MODEL     = os.getenv("OLLAMA_MODEL",     OLLAMA_DEFAULT_MODEL)
TOP_K_RESULTS        = int(os.getenv("TOP_K_RESULTS",    str(_DEF_TOP_K)))
RERANKER_MODEL       = os.getenv("RERANKER_MODEL", _DEF_RERANKER)
RERANK_TOP_N         = int(os.getenv("RERANK_TOP_N", str(_DEF_RERANK_TOP_N)))
MIN_CE_RELEVANCE     = float(os.getenv("MIN_CE_RELEVANCE", str(_DEF_MIN_CE_REL)))
MIN_CE_REJECT        = float(os.getenv("MIN_CE_REJECT",    str(_DEF_MIN_CE_REJ)))

# Search tuning
DENSE_PREFETCH_LIMIT   = int(os.getenv("DENSE_PREFETCH_LIMIT",  str(_DEF_DENSE_PF)))
SPARSE_PREFETCH_LIMIT  = int(os.getenv("SPARSE_PREFETCH_LIMIT", str(_DEF_SPARSE_PF)))
ADMIN_WEB_PREFETCH_LIMIT = int(os.getenv("ADMIN_WEB_PREFETCH_LIMIT", str(_DEF_ADMIN_WEB_PF)))
ADMIN_SPARSE_PREFETCH_LIMIT = int(os.getenv("ADMIN_SPARSE_PREFETCH_LIMIT", str(_DEF_ADMIN_SPARSE_PF)))
RRF_LIMIT_MULTIPLIER   = int(os.getenv("RRF_LIMIT_MULTIPLIER",  str(_DEF_RRF_MULT)))
CONTACT_PREFETCH_LIMIT = int(os.getenv("CONTACT_PREFETCH_LIMIT", str(_DEF_CONTACT_PF)))
CONTACT_RESULT_LIMIT   = int(os.getenv("CONTACT_RESULT_LIMIT",   str(_DEF_CONTACT_RL)))
CALENDAR_SOURCE_CAP    = int(os.getenv("CALENDAR_SOURCE_CAP",    str(_DEF_CAL_CAP)))
CE_CONTEXT_MARGIN      = float(os.getenv("CE_CONTEXT_MARGIN",  str(_DEF_CE_CTX)))
CE_EXTRA_MARGIN        = float(os.getenv("CE_EXTRA_MARGIN",    str(_DEF_CE_EXTRA)))
CE_ABS_FLOOR           = float(os.getenv("CE_ABS_FLOOR",       str(_DEF_CE_FLOOR)))
CE_AUTHORITY_FLOOR     = float(os.getenv("CE_AUTHORITY_FLOOR", str(_DEF_CE_AUTH_FLOOR)))
MAX_CONTEXT_CHARS      = int(os.getenv("MAX_CONTEXT_CHARS", str(_DEF_MAX_CTX_CHARS)))

# =============================================================================
# SHARED TYPES
# =============================================================================

class _SearchResults(list):
    """list subclass with a max_ce_score attribute."""
    max_ce_score: float | None = None


# =============================================================================
# MUTABLE GLOBAL STATE (populated during init)
# =============================================================================

_FAI_PROGRAMS: list[str] = []  # study programme names, loaded from DB at startup


# =============================================================================
# SHARED UTILITY FUNCTIONS
# =============================================================================

@functools.lru_cache(maxsize=65536)
def _normalize_match_text(text: str) -> str:
    """Strip diacritics and lowercase for fuzzy matching."""
    normalized = unicodedata.normalize('NFKD', text or '')
    normalized = ''.join(ch for ch in normalized if not unicodedata.combining(ch))
    return normalized.lower()


_FAQ_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_FAQ_WS_RE = re.compile(r"\s+")


@functools.lru_cache(maxsize=65536)
def _normalize_faq_query(text: str) -> str:
    """NFKD + lowercase + strip diacritics + strip punctuation + collapse whitespace."""
    base = _normalize_match_text(text or "")
    base = _FAQ_PUNCT_RE.sub(" ", base)
    return _FAQ_WS_RE.sub(" ", base).strip()


def _query_has_any(query: str, needles: tuple[str, ...]) -> bool:
    """True if any needle appears in the normalized query."""
    normalized = _normalize_match_text(query)
    return any(needle in normalized for needle in needles)


def _payload_locator(payload: dict) -> str:
    """Combined normalized url+source+title string for matching."""
    return ' '.join(
        _normalize_match_text(str(payload.get(key, '')))
        for key in ('url', 'source', 'title')
    )


def _merge_unique_points(*point_lists: list) -> list:
    """Merge point lists keeping first occurrence of each ID."""
    merged = []
    seen_ids = set()
    for point_list in point_lists:
        for point in point_list:
            point_id = getattr(point, 'id', None)
            if point_id in seen_ids:
                continue
            seen_ids.add(point_id)
            merged.append(point)
    return merged


# =============================================================================
# MODEL & CLIENT INITIALIZATION
# =============================================================================

def _resolve_hf_snapshot(model_name: str) -> str:
    """Return local HF snapshot path if the model is cached, else the name itself."""
    hub_dir = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    repo_dir = hub_dir / f"models--{model_name.replace('/', '--')}"

    refs_main = repo_dir / "refs" / "main"
    if refs_main.exists():
        snapshot = repo_dir / "snapshots" / refs_main.read_text(encoding="utf-8").strip()
        if snapshot.exists():
            return str(snapshot)

    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.exists():
        snapshots = sorted(
            (path for path in snapshots_dir.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if snapshots:
            return str(snapshots[0])

    return model_name


def _select_embedding_device() -> tuple[str, str]:
    """Prefer CUDA when available, fall back to CPU."""
    forced_device = os.getenv("EMBEDDING_DEVICE", "").strip().lower()
    torch_cuda_version = getattr(getattr(torch, "version", None), "cuda", None) if torch else None

    if forced_device in {"cuda", "cpu"}:
        if forced_device == "cuda":
            if torch and torch.cuda.is_available():
                return "cuda", f"vynuceno přes EMBEDDING_DEVICE=cuda ({torch.cuda.get_device_name(0)})"
            if not torch or not torch_cuda_version:
                return "cpu", "EMBEDDING_DEVICE=cuda nelze použít: PyTorch build bez CUDA podpory"
            return "cpu", "EMBEDDING_DEVICE=cuda nelze použít: CUDA není na zařízení dostupná"
        return "cpu", "vynuceno přes EMBEDDING_DEVICE=cpu"

    if torch and torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    if not torch or not torch_cuda_version:
        return "cpu", "PyTorch build bez CUDA podpory"
    return "cpu", "CUDA není na zařízení dostupná"


EMBEDDING_DEVICE, EMBEDDING_DEVICE_REASON = _select_embedding_device()

_startup_t0 = time.perf_counter()

_t = time.perf_counter()
print("🔄 Načítám dense embedding model (BGE-M3 remote API)...")
from backend.bge_client import BgeM3Embedder
embedding_model = BgeM3Embedder()
if not embedding_model.is_available():
    print("⚠️  BGE-M3 API nedostupné, bude se používat lokální CPU fallback")
else:
    print("✅ BGE-M3 API dostupné")
print(f"   ⏱ dense model init: {time.perf_counter()-_t:.1f}s")

_t = time.perf_counter()
print("🔄 Načítám sparse model (BM25)...")
sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
print(f"   ⏱ sparse model: {time.perf_counter()-_t:.1f}s")

_t = time.perf_counter()
print("🔄 Načítám cross-encoder reranker...")
try:
    from sentence_transformers import CrossEncoder as _CrossEncoder
    _reranker_path = _resolve_hf_snapshot(RERANKER_MODEL)
    _reranker_dtype = os.getenv("RERANKER_DTYPE", _DEF_RERANKER_DTYPE)
    reranker = _CrossEncoder(
        _reranker_path,
        device=EMBEDDING_DEVICE,
        max_length=RERANKER_MAX_LENGTH,
        trust_remote_code=True,
        model_kwargs={"dtype": _reranker_dtype},
        tokenizer_kwargs={"fix_mistral_regex": True},
    )
    _RERANKER_AVAILABLE = True
    print(f"✅ Reranker: {RERANKER_MODEL} (device: {EMBEDDING_DEVICE})")
except Exception as _reranker_err:
    reranker = None
    _RERANKER_AVAILABLE = False
    print(f"⚠️  Reranker nedostupný ({_reranker_err}), pokračuji bez rerankingu")
print(f"   ⏱ reranker: {time.perf_counter()-_t:.1f}s")

_t = time.perf_counter()
print("🔄 Připojuji se k Qdrant...")
if not QDRANT_URL:
    print("⚠️  QDRANT_URL není nastavena! Qdrant musí běžet v Dockeru.")
    print("   Spusťte: docker compose up -d qdrant")
    print("   Nebo nastavte QDRANT_URL v .env souboru.")
    sys.exit(1)
# Qdrant default timeout 5s, bumped to 30s for parallel eval (--workers 8).
client = QdrantClient(url=QDRANT_URL, timeout=30)
print(f"   Režim: server ({QDRANT_URL})")
total_chunks = client.count(collection_name=COLLECTION_NAME).count
print(f"✅ Načteno {total_chunks} chunků (indexovaných úryvků) z databáze")
print(f"   ⏱ Qdrant init: {time.perf_counter()-_t:.1f}s\n")
