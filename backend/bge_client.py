#!/usr/bin/env python3
"""
BGE-M3 embedding client with remote API + local CPU fallback.

Primary: POSTs texts to a BGE-M3 inference API. On connection failure after
retries, falls back to loading BAAI/bge-m3 locally on CPU and serves every
subsequent call from there. Once fallback is active it stays active for the
process lifetime — students should not pay the retry-timeout cost on every query.

encode() returns an L2-normalized np.ndarray of shape (n, 1024), matching what
the rest of the codebase expects for cosine-similarity math.

Does NOT import from config.py to avoid triggering heavy model loads.
"""
import logging
import os
import random
import threading
import time

import numpy as np
import requests

from backend.constants import BGE_M3_API_URL_DEFAULT, BGE_M3_API_TIMEOUT, BGE_M3_API_BATCH_SIZE

log = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_RETRIES = 3
_LOCAL_MODEL_NAME = "BAAI/bge-m3"


class BgeM3Embedder:
    """BGE-M3 embedder: remote API first, local CPU fallback on failure."""

    def __init__(self, api_url: str | None = None, timeout: int | None = None):
        self.api_url = api_url or os.getenv("BGE_M3_API_URL", BGE_M3_API_URL_DEFAULT)
        self.timeout = timeout or BGE_M3_API_TIMEOUT
        self.session = requests.Session()
        # Optional API key authentication (set BGE_API_KEY in .env to enable).
        # The GCP VM server rejects requests without it if configured server-side;
        # when the server runs without BGE_API_KEY set, this header is ignored.
        api_key = os.getenv("BGE_API_KEY", "")
        if api_key:
            self.session.headers["X-API-Key"] = api_key
        self.last_latency: float = 0.0
        self._local_model = None   # lazy-loaded on first fallback
        self._use_local = False    # sticky once API has failed
        self._local_lock = threading.Lock()

    # ── Remote API call with retry ──────────────────────────────────────
    def _embed_remote(self, texts: list[str]) -> list[list[float]]:
        last_err = None
        for attempt in range(_MAX_RETRIES):
            try:
                t0 = time.perf_counter()
                resp = self.session.post(
                    self.api_url,
                    json={"texts": texts},
                    timeout=self.timeout,
                )
                self.last_latency = time.perf_counter() - t0

                if resp.status_code in _RETRYABLE_STATUS:
                    wait = (2 ** attempt) + random.uniform(0, 1)
                    log.warning("BGE-M3 API returned %d, retry %d/%d in %.1fs",
                                resp.status_code, attempt + 1, _MAX_RETRIES, wait)
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                embeddings = resp.json()["embeddings"]
                if len(embeddings) != len(texts):
                    raise ValueError(
                        f"BGE-M3 API returned {len(embeddings)} vectors for {len(texts)} inputs"
                    )
                if embeddings and len(embeddings[0]) != 1024:
                    raise ValueError(f"Expected 1024-dim vectors, got {len(embeddings[0])}")
                return embeddings

            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
                wait = (2 ** attempt) + random.uniform(0, 1)
                log.warning("BGE-M3 API connection error (%s), retry %d/%d in %.1fs",
                            type(e).__name__, attempt + 1, _MAX_RETRIES, wait)
                time.sleep(wait)

            except requests.HTTPError:
                raise

        raise ConnectionError(f"BGE-M3 API failed after {_MAX_RETRIES} retries: {last_err}")

    # ── Local CPU fallback ──────────────────────────────────────────────
    def _ensure_local_model(self):
        with self._local_lock:
            if self._local_model is not None:
                return
            log.warning("BGE-M3 API unreachable, loading local model %s on CPU "
                        "(first call will be slow, ~2GB download if not cached)",
                        _LOCAL_MODEL_NAME)
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError(
                    "BGE-M3 API unreachable and sentence_transformers is not installed — "
                    "local CPU fallback unavailable. Install with: pip install sentence-transformers"
                ) from e
            self._local_model = SentenceTransformer(_LOCAL_MODEL_NAME, device="cpu")
            log.info("BGE-M3 local CPU model ready")

    def _embed_local(self, texts: list[str]) -> np.ndarray:
        self._ensure_local_model()
        t0 = time.perf_counter()
        vecs = self._local_model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        self.last_latency = time.perf_counter() - t0
        return np.asarray(vecs, dtype=np.float32)

    # ── Public interface ────────────────────────────────────────────────
    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        """Return L2-normalized embeddings as np.ndarray of shape (n, 1024).

        Kwargs accepted for SentenceTransformer compatibility but mostly ignored
        (normalization is always on; show_progress_bar and batch_size honored).
        """
        if self._use_local:
            return self._embed_local(texts)

        batch_size = kwargs.get("batch_size", BGE_M3_API_BATCH_SIZE)
        try:
            if len(texts) <= batch_size:
                raw = self._embed_remote(texts)
            else:
                raw = []
                for i in range(0, len(texts), batch_size):
                    raw.extend(self._embed_remote(texts[i:i + batch_size]))
        except ConnectionError as e:
            log.error("BGE-M3 API unavailable, switching to local CPU fallback: %s", e)
            self._use_local = True
            return self._embed_local(texts)

        arr = np.asarray(raw, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        return arr / norms

    def is_available(self) -> bool:
        """Pure ping to the remote API — does NOT flip the local fallback flag.

        Returns True if the remote API responds successfully. Returns False on any
        failure; callers should treat False as "local fallback will kick in on first
        real encode() call".
        """
        try:
            resp = self.session.post(
                self.api_url,
                json={"texts": ["ping"]},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            embeddings = resp.json().get("embeddings", [])
            return len(embeddings) == 1 and len(embeddings[0]) == 1024
        except Exception:
            return False
