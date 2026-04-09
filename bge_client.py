#!/usr/bin/env python3
"""
BGE-M3 remote embedding client.

Wraps the professor's BGE-M3 API endpoint with a SentenceTransformer-compatible
.encode() interface, retry logic, batching, health checks, and latency tracking.

Does NOT import from config.py to avoid triggering heavy model loads.
"""
import logging
import os
import random
import time

import requests

from constants import BGE_M3_API_URL_DEFAULT, BGE_M3_API_TIMEOUT, BGE_M3_API_BATCH_SIZE

log = logging.getLogger(__name__)

# Transient HTTP errors worth retrying
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_RETRIES = 3


class BgeM3Embedder:
    """Drop-in replacement for SentenceTransformer.encode() backed by remote BGE-M3 API."""

    def __init__(self, api_url: str | None = None, timeout: int | None = None):
        self.api_url = api_url or os.getenv("BGE_M3_API_URL", BGE_M3_API_URL_DEFAULT)
        self.timeout = timeout or BGE_M3_API_TIMEOUT
        self.session = requests.Session()
        self.last_latency: float = 0.0  # seconds, updated after each API call

    # ── Core API call with retry ────────────────────────────────────────
    def _embed_raw(self, texts: list[str]) -> list[list[float]]:
        """POST texts to BGE-M3 API, return embeddings. Retries on transient errors."""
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
                data = resp.json()
                embeddings = data["embeddings"]

                # Validate dimensions
                if embeddings and len(embeddings[0]) != 1024:
                    raise ValueError(f"Expected 1024-dim vectors, got {len(embeddings[0])}")

                return embeddings

            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
                wait = (2 ** attempt) + random.uniform(0, 1)
                log.warning("BGE-M3 API connection error (%s), retry %d/%d in %.1fs",
                            type(e).__name__, attempt + 1, _MAX_RETRIES, wait)
                time.sleep(wait)

            except requests.HTTPError as e:
                # Non-retryable HTTP errors (4xx except 429)
                raise

        raise ConnectionError(
            f"BGE-M3 API failed after {_MAX_RETRIES} retries: {last_err}"
        )

    # ── Batched embedding ───────────────────────────────────────────────
    def embed_batched(self, texts: list[str], batch_size: int | None = None) -> list[list[float]]:
        """Embed a large list of texts in batches."""
        bs = batch_size or BGE_M3_API_BATCH_SIZE
        all_embeddings = []
        for i in range(0, len(texts), bs):
            batch = texts[i:i + bs]
            all_embeddings.extend(self._embed_raw(batch))
        return all_embeddings

    # ── SentenceTransformer-compatible interface ────────────────────────
    def encode(self, texts: list[str], **kwargs) -> list[list[float]]:
        """
        Match SentenceTransformer.encode() signature.

        Accepts and ignores batch_size, show_progress_bar, normalize_embeddings
        kwargs for compatibility.
        """
        batch_size = kwargs.get("batch_size", BGE_M3_API_BATCH_SIZE)
        if len(texts) <= batch_size:
            return self._embed_raw(texts)
        return self.embed_batched(texts, batch_size=batch_size)

    # ── Health check ────────────────────────────────────────────────────
    def is_available(self) -> bool:
        """Quick connectivity check — sends a single-word test embed."""
        try:
            result = self._embed_raw(["test"])
            return len(result) == 1 and len(result[0]) == 1024
        except Exception:
            return False
