#!/usr/bin/env python3
"""
Shared configuration, model initialization, and utility functions for the RAG chatbot.
All other modules import shared state from here to avoid circular dependencies.
"""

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
from typing import NamedTuple

# Fix Windows console encoding for emoji/Unicode output
if sys.platform == "win32" and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Suppress noisy warnings from model internals
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", message=".*torch_dtype.*")
warnings.filterwarnings("ignore", message=".*flash_attn.*")
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

import requests

# Load .env file if present (python-dotenv not required — manual parse)
_env_path = Path(__file__).parent / '.env'
if _env_path.exists():
    for _line in _env_path.read_text(encoding='utf-8').splitlines():
        _line = _line.strip()
        if _line and not _line.startswith('#') and '=' in _line:
            _k, _v = _line.split('=', 1)
            os.environ.setdefault(_k.strip(), _v.strip())

from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models
from qdrant_client.models import FusionQuery, Fusion, Prefetch, SparseVector
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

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
# CONFIGURATION CONSTANTS
# =============================================================================

QDRANT_URL       = os.getenv("QDRANT_URL")
COLLECTION_NAME  = os.getenv("COLLECTION_NAME",  "fai_utb")
EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL",  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
SPARSE_MODEL     = os.getenv("SPARSE_MODEL",     "Qdrant/bm25")
OLLAMA_URL       = os.getenv("OLLAMA_URL",       "http://10.5.32.17:11434/api/generate")
OLLAMA_MODEL     = os.getenv("OLLAMA_MODEL",     "llama3.1:latest")
TOP_K_RESULTS        = int(os.getenv("TOP_K_RESULTS",    "15"))
RERANKER_MODEL       = os.getenv("RERANKER_MODEL", "jinaai/jina-reranker-v2-base-multilingual")
RERANK_TOP_N         = int(os.getenv("RERANK_TOP_N", "20"))
MIN_CE_RELEVANCE     = float(os.getenv("MIN_CE_RELEVANCE", "0.15"))  # warn LLM below this
MIN_CE_REJECT        = float(os.getenv("MIN_CE_REJECT",    "0.08"))  # hard reject below this

MAX_PER_SOURCE  = 3   # Max chunks per individual page
MAX_PER_PROGRAM = 5   # Max chunks per study programme

# Search tuning
DENSE_PREFETCH_LIMIT   = int(os.getenv("DENSE_PREFETCH_LIMIT",  "300"))
SPARSE_PREFETCH_LIMIT  = int(os.getenv("SPARSE_PREFETCH_LIMIT", "500"))
ADMIN_WEB_PREFETCH_LIMIT = int(os.getenv("ADMIN_WEB_PREFETCH_LIMIT", "200"))
ADMIN_SPARSE_PREFETCH_LIMIT = int(os.getenv("ADMIN_SPARSE_PREFETCH_LIMIT", "120"))
RRF_LIMIT_MULTIPLIER   = int(os.getenv("RRF_LIMIT_MULTIPLIER",  "8"))
CONTACT_PREFETCH_LIMIT = int(os.getenv("CONTACT_PREFETCH_LIMIT", "30"))
CONTACT_RESULT_LIMIT   = int(os.getenv("CONTACT_RESULT_LIMIT",   "5"))
CALENDAR_SOURCE_CAP    = int(os.getenv("CALENDAR_SOURCE_CAP",    "5"))
CE_CONTEXT_MARGIN      = float(os.getenv("CE_CONTEXT_MARGIN",  "0.30"))
CE_EXTRA_MARGIN        = float(os.getenv("CE_EXTRA_MARGIN",    "0.40"))
CE_ABS_FLOOR           = float(os.getenv("CE_ABS_FLOOR",       "0.20"))

# =============================================================================
# SHARED TYPES
# =============================================================================

class _SearchResults(list):
    """list subclass that carries an extra max_ce_score attribute."""
    max_ce_score: float | None = None


class _AuthorityPoint(NamedTuple):
    id:      int
    payload: dict
    score:   float = 0.0


# =============================================================================
# MUTABLE GLOBAL STATE (populated during init)
# =============================================================================

# Study programme names discovered from DB at startup.
_FAI_PROGRAMS: list[str] = []

# Authority page cache — populated once at startup.
_AUTHORITY_CACHE_FILE = Path(__file__).parent / ".authority_cache.json"
_CACHED_STUDY_OFFICE_POINTS:      list[_AuthorityPoint] = []
_CACHED_ADMISSIONS_POINTS:        list[_AuthorityPoint] = []
_CACHED_PROGRAM_POINTS:           list[_AuthorityPoint] = []
_CACHED_ACADEMIC_CALENDAR_POINTS: list[_AuthorityPoint] = []
_CACHED_STUDY_RULES_POINTS:       list[_AuthorityPoint] = []


# =============================================================================
# SHARED UTILITY FUNCTIONS
# =============================================================================

# Strip diacritics and lowercase for fuzzy matching
@functools.lru_cache(maxsize=4096)
def _normalize_match_text(text: str) -> str:
    normalized = unicodedata.normalize('NFKD', text or '')
    normalized = ''.join(ch for ch in normalized if not unicodedata.combining(ch))
    return normalized.lower()


# Check if any of the needle substrings appear in the normalized query
def _query_has_any(query: str, needles: tuple[str, ...]) -> bool:
    normalized = _normalize_match_text(query)
    return any(needle in normalized for needle in needles)


# Build a combined normalized string from url+source+title for matching
def _payload_locator(payload: dict) -> str:
    return ' '.join(
        _normalize_match_text(str(payload.get(key, '')))
        for key in ('url', 'source', 'title')
    )


# Merge multiple point lists, keeping only the first occurrence of each ID
def _merge_unique_points(*point_lists: list) -> list:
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
    """Return a local Hugging Face snapshot path when the model is already cached."""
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
    """Prefer CUDA when PyTorch supports it; otherwise fall back to CPU."""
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


RESOLVED_EMBEDDING_MODEL = _resolve_hf_snapshot(EMBEDDING_MODEL)
EMBEDDING_DEVICE, EMBEDDING_DEVICE_REASON = _select_embedding_device()

_startup_t0 = time.perf_counter()

_t = time.perf_counter()
print("🔄 Načítám dense embedding model...")
if RESOLVED_EMBEDDING_MODEL != EMBEDDING_MODEL:
    print(f"   Dense model z lokální cache: {RESOLVED_EMBEDDING_MODEL}")
print(f"   Dense device: {EMBEDDING_DEVICE} ({EMBEDDING_DEVICE_REASON})")
embedding_model = SentenceTransformer(RESOLVED_EMBEDDING_MODEL, device=EMBEDDING_DEVICE)
print(f"   ⏱ dense model: {time.perf_counter()-_t:.1f}s")

_t = time.perf_counter()
print("🔄 Načítám sparse model (BM25)...")
sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
print(f"   ⏱ sparse model: {time.perf_counter()-_t:.1f}s")

_t = time.perf_counter()
print("🔄 Načítám cross-encoder reranker...")
try:
    from sentence_transformers import CrossEncoder as _CrossEncoder
    _reranker_path = _resolve_hf_snapshot(RERANKER_MODEL)
    reranker = _CrossEncoder(
        _reranker_path,
        device=EMBEDDING_DEVICE,
        max_length=1024,
        trust_remote_code=True,
        model_kwargs={"dtype": "auto"},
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
client = QdrantClient(url=QDRANT_URL)
print(f"   Režim: server ({QDRANT_URL})")
total_chunks = client.count(collection_name=COLLECTION_NAME).count
print(f"✅ Načteno {total_chunks} chunků (indexovaných úryvků) z databáze")
print(f"   ⏱ Qdrant init: {time.perf_counter()-_t:.1f}s\n")
