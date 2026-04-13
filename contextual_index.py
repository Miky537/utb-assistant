#!/usr/bin/env python3
"""
Contextual chunk-prefix indexer.

Standalone batch tool that generates LLM contextual descriptions for narrative
chunks (web_page / pdf_page) and stores them in ``contextual_descriptions.json``.
Descriptions are later prepended to chunk text in ``update_pipeline.py`` via
``chunking.prepend_context`` so the embedding model sees an explicit
doc-level framing sentence before the body.

Design goals:
    - Zero imports from ``config.py`` (avoids loading embedding/reranker models).
    - Atomic checkpoint + descriptions writes survive Ollama or BGE crashes.
    - SIGINT handler flushes in-flight results before exiting.
    - Ollama watchdog tracks rolling latency and pauses on slowdowns.
    - Configurable concurrency (school Ollama typically handles 2-4 parallel).

Commands
--------
    python contextual_index.py --stats
        Print target chunk counts and progress vs existing descriptions.

    python contextual_index.py --select-pilot
        Run baseline retrieval over the synthetic eval set, collect sources
        that appear in top-15, and write ``contextual_pilot_sources.json``.
        Pilot generation then only targets chunks from these sources, so the
        eval delta is measurable.

    python contextual_index.py --generate [--pilot] [--workers N] [--limit N]
        Main loop: scroll Qdrant, filter target chunks, call Ollama, save.
        Resumable — already-described chunks are skipped.

    python contextual_index.py --apply [--pilot]
        Re-embed prefixed chunks via BGE API and upsert to Qdrant in-place.
        Only touches chunks that have a description.

The script is intentionally a single file: no package structure, no shared
state beyond a few small JSON files on disk.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# Force UTF-8 stdout on Windows so emoji prints don't crash under cp1250,
# and line-buffer so `tail -f` on generate logs shows live progress.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except AttributeError:
    pass

# ---------------------------------------------------------------------------
# .env loader (no python-dotenv dependency)
# ---------------------------------------------------------------------------
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
DESCRIPTIONS_FILE = ROOT / "contextual_descriptions.json"
CHECKPOINT_FILE = ROOT / ".contextual_checkpoint.json"
PILOT_SOURCES_FILE = ROOT / "contextual_pilot_sources.json"
USABLE_CONTENT_FILE = ROOT / "fai_analysis_output" / "usable_content.json"
PDF_CACHE_DIR = ROOT / "downloaded_pdfs"

QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION", "fai_utb_bge")

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")

from constants import BGE_M3_API_URL_DEFAULT
BGE_API_URL = os.environ.get("BGE_M3_API_URL", os.environ.get("BGE_API_URL", BGE_M3_API_URL_DEFAULT))
BGE_API_KEY = os.environ.get("BGE_API_KEY", "")  # sent as X-API-Key if set

DOC_TEXT_MAX_CHARS = 4000
TARGET_CONTENT_KINDS = frozenset({"web_page", "pdf_page", "content"})

# Ollama call tuning
OLLAMA_TIMEOUT = 30          # per-request seconds
OLLAMA_RETRIES = 3           # total attempts
OLLAMA_BACKOFFS = (2, 5, 15) # seconds between retries
OLLAMA_NUM_PREDICT = 150
OLLAMA_TEMPERATURE = 0.1

# Watchdog: warn if rolling 10-call avg exceeds SLOW_FACTOR × baseline
WATCHDOG_WINDOW = 10
WATCHDOG_SLOW_FACTOR = 2.5
WATCHDOG_PAUSE_SECONDS = 30
WATCHDOG_FAIL_STREAK_PAUSE = 120  # after 3 consecutive failures

# Checkpoint cadence
CHECKPOINT_EVERY = 25
STATS_EVERY = 50

# ---------------------------------------------------------------------------
# Prompt (copied from experiment_contextual.py — tested, in Czech)
# ---------------------------------------------------------------------------
CONTEXT_PROMPT_TEMPLATE = """<document>
{doc_text}
</document>

Toto je úryvek z výše uvedeného dokumentu:
<chunk>
{chunk_text}
</chunk>

Napiš stručný kontext (1-2 věty v češtině), který vysvětlí, o čem tento úryvek pojednává v rámci celého dokumentu. Kontext by měl pomoci čtenáři pochopit, kam úryvek patří, aniž by opakoval jeho obsah. Odpověz POUZE kontextem, bez úvodu ani vysvětlení."""


# ---------------------------------------------------------------------------
# Atomic JSON IO
# ---------------------------------------------------------------------------
def atomic_write_json(path: Path, data) -> None:
    """Write to tmp then os.replace — crash during write can't corrupt the target."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"⚠  Failed to read {path.name}: {e}  (using default)")
        return default


# ---------------------------------------------------------------------------
# Doc-text map: source-key -> full document text
# ---------------------------------------------------------------------------
def build_doc_text_map() -> dict[str, str]:
    """Build {doc_key: full_text}. doc_key mirrors the string_id doc prefix.

    - Web docs: key = f"web_{post_id}", text = '\\n\\n'.join(content_parts)
    - PDF docs: key = f"mdocs_{N}",   text = '\\n\\n'.join(p.narrative_text or p.text)
    """
    m: dict[str, str] = {}

    # Web
    if USABLE_CONTENT_FILE.exists():
        print(f"📄 Loading web content from {USABLE_CONTENT_FILE.name}...")
        with open(USABLE_CONTENT_FILE, "r", encoding="utf-8") as f:
            web_data = json.load(f)
        for d in web_data:
            post_id = d.get("id")
            if post_id is None:
                continue
            parts = d.get("content_parts") or []
            text = "\n\n".join(t for _kind, t in parts if t)
            if text:
                m[f"web_{post_id}"] = text
        print(f"   {sum(1 for k in m if k.startswith('web_'))} web docs")
    else:
        print(f"⚠  {USABLE_CONTENT_FILE} not found — web chunks will have empty doc_text")

    # PDFs
    if PDF_CACHE_DIR.exists():
        print(f"📄 Loading PDF caches from {PDF_CACHE_DIR.name}...")
        loaded = 0
        for cache_file in PDF_CACHE_DIR.glob("mdocs_*.cache.json"):
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            pages = data.get("pages") or []
            page_texts = []
            for p in pages:
                t = p.get("narrative_text") or p.get("text") or ""
                if t:
                    page_texts.append(t)
            if not page_texts:
                continue
            # mdocs_12345.cache.json -> mdocs_12345
            stem = cache_file.stem.replace(".cache", "")
            m[stem] = "\n\n".join(page_texts)
            loaded += 1
        print(f"   {loaded} PDF docs")
    else:
        print(f"⚠  {PDF_CACHE_DIR} not found — PDF chunks will have empty doc_text")

    return m


_STRING_ID_WEB_RE = re.compile(r"^(web_\d+)")
_STRING_ID_PDF_RE = re.compile(r"^pdf_(mdocs_\d+)")


def derive_doc_key(payload: dict) -> str | None:
    """Map a chunk payload to its doc-text-map key. Returns None if unknown."""
    sid = payload.get("string_id", "") or ""
    if not sid:
        return None
    m = _STRING_ID_WEB_RE.match(sid)
    if m:
        return m.group(1)
    m = _STRING_ID_PDF_RE.match(sid)
    if m:
        return m.group(1)
    return None


def is_target_chunk(payload: dict) -> bool:
    return (payload.get("content_kind") or "") in TARGET_CONTENT_KINDS


# ---------------------------------------------------------------------------
# Qdrant access (minimal, avoid importing config.py)
# ---------------------------------------------------------------------------
def get_qdrant_client():
    from qdrant_client import QdrantClient
    return QdrantClient(url=QDRANT_URL, timeout=120)


def scroll_target_chunks(client, limit_total: int | None = None):
    """Yield (point_id_str, payload) for every target chunk in the collection."""
    offset = None
    seen = 0
    while True:
        pts, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=2000,
            with_payload=True,
            with_vectors=False,
            offset=offset,
        )
        for p in pts:
            if not is_target_chunk(p.payload or {}):
                continue
            yield str(p.id), (p.payload or {})
            seen += 1
            if limit_total is not None and seen >= limit_total:
                return
        if offset is None:
            return


# ---------------------------------------------------------------------------
# Ollama watchdog + call wrapper
# ---------------------------------------------------------------------------
class Watchdog:
    """Thread-safe rolling latency tracker. Flags slowdowns and fail streaks."""

    def __init__(self):
        self._lock = threading.Lock()
        self._latencies: deque[float] = deque(maxlen=WATCHDOG_WINDOW)
        self._baseline: float | None = None  # median of first 10 successes
        self._baseline_samples: list[float] = []
        self._fail_streak = 0
        self._paused_until = 0.0

    def record_success(self, latency: float) -> None:
        with self._lock:
            self._latencies.append(latency)
            self._fail_streak = 0
            if self._baseline is None and len(self._baseline_samples) < 10:
                self._baseline_samples.append(latency)
                if len(self._baseline_samples) == 10:
                    srt = sorted(self._baseline_samples)
                    self._baseline = srt[len(srt) // 2]
                    print(f"   [watchdog] baseline latency set: {self._baseline:.2f}s",
                          flush=True)

    def record_failure(self) -> int:
        with self._lock:
            self._fail_streak += 1
            return self._fail_streak

    def maybe_pause(self) -> None:
        """Call before each new request. Blocks if in pause window."""
        now = time.time()
        with self._lock:
            remaining = self._paused_until - now
        if remaining > 0:
            print(f"   [watchdog] pausing {remaining:.0f}s (slowdown/failures)",
                  flush=True)
            time.sleep(remaining)

    def check_slowdown(self) -> bool:
        with self._lock:
            if self._baseline is None or len(self._latencies) < WATCHDOG_WINDOW:
                return False
            avg = sum(self._latencies) / len(self._latencies)
            if avg > WATCHDOG_SLOW_FACTOR * self._baseline:
                self._paused_until = time.time() + WATCHDOG_PAUSE_SECONDS
                print(f"   [watchdog] SLOWDOWN: rolling avg {avg:.1f}s vs baseline "
                      f"{self._baseline:.1f}s — pausing {WATCHDOG_PAUSE_SECONDS}s",
                      flush=True)
                return True
        return False

    def trigger_fail_pause(self) -> None:
        with self._lock:
            self._paused_until = time.time() + WATCHDOG_FAIL_STREAK_PAUSE
        print(f"   [watchdog] 3 consecutive failures — pausing "
              f"{WATCHDOG_FAIL_STREAK_PAUSE}s", flush=True)

    def stats(self) -> dict:
        with self._lock:
            n = len(self._latencies)
            avg = (sum(self._latencies) / n) if n else 0.0
            return {
                "rolling_avg": avg,
                "baseline": self._baseline or 0.0,
                "window": n,
                "fail_streak": self._fail_streak,
            }


def call_ollama(doc_text: str, chunk_text: str, watchdog: Watchdog) -> tuple[str | None, float]:
    """Call Ollama with retries. Returns (description_or_None, elapsed_seconds)."""
    prompt = CONTEXT_PROMPT_TEMPLATE.format(
        doc_text=(doc_text or "")[:DOC_TEXT_MAX_CHARS],
        chunk_text=chunk_text,
    )
    body = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": OLLAMA_TEMPERATURE,
            "num_predict": OLLAMA_NUM_PREDICT,
        },
    }

    t_start = time.perf_counter()
    for attempt in range(OLLAMA_RETRIES):
        watchdog.maybe_pause()
        try:
            t0 = time.perf_counter()
            resp = requests.post(OLLAMA_URL, json=body, timeout=OLLAMA_TIMEOUT)
            resp.raise_for_status()
            latency = time.perf_counter() - t0
            text = (resp.json().get("response") or "").strip()
            if not text:
                raise RuntimeError("empty response")
            watchdog.record_success(latency)
            watchdog.check_slowdown()
            return text, time.perf_counter() - t_start
        except Exception as e:
            streak = watchdog.record_failure()
            if attempt == OLLAMA_RETRIES - 1:
                print(f"   ⚠ ollama failed after {OLLAMA_RETRIES} attempts: {e}",
                      flush=True)
                if streak >= 3:
                    watchdog.trigger_fail_pause()
                return None, time.perf_counter() - t_start
            time.sleep(OLLAMA_BACKOFFS[attempt])
    return None, time.perf_counter() - t_start


# ---------------------------------------------------------------------------
# Shared generator state (used by --generate)
# ---------------------------------------------------------------------------
class GenState:
    """Holds descriptions + checkpoint. Saves atomically under a lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.descriptions: dict[str, str] = load_json(DESCRIPTIONS_FILE, {}) or {}
        self.checkpoint: dict = load_json(CHECKPOINT_FILE, {}) or {}
        self.dirty = 0
        self.since_checkpoint = 0

        self.stats = {
            "generated": 0,
            "skipped_existing": 0,
            "skipped_no_doc": 0,
            "failed": 0,
            "total_seconds": 0.0,
            "slowest_latency": 0.0,
            "slowest_id": "",
            "started_at": time.time(),
        }

    def has(self, pid: str) -> bool:
        return pid in self.descriptions

    def add(self, pid: str, desc: str, latency: float) -> None:
        with self.lock:
            self.descriptions[pid] = desc
            self.dirty += 1
            self.since_checkpoint += 1
            self.stats["generated"] += 1
            self.stats["total_seconds"] += latency
            if latency > self.stats["slowest_latency"]:
                self.stats["slowest_latency"] = latency
                self.stats["slowest_id"] = pid

    def record_fail(self) -> None:
        with self.lock:
            self.stats["failed"] += 1

    def record_skip_no_doc(self) -> None:
        with self.lock:
            self.stats["skipped_no_doc"] += 1

    def maybe_flush(self, force: bool = False) -> None:
        with self.lock:
            should = force or self.since_checkpoint >= CHECKPOINT_EVERY
            if not should:
                return
            atomic_write_json(DESCRIPTIONS_FILE, self.descriptions)
            self.checkpoint = {
                "last_save_at": time.time(),
                "generated_count": self.stats["generated"],
                "failed_count": self.stats["failed"],
            }
            atomic_write_json(CHECKPOINT_FILE, self.checkpoint)
            self.since_checkpoint = 0


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_stats(args) -> None:
    client = get_qdrant_client()
    total = client.count(collection_name=COLLECTION_NAME).count

    per_kind: Counter = Counter()
    scrolled = 0
    for pid, payload in scroll_target_chunks(client):
        per_kind[payload.get("content_kind") or "_unknown"] += 1
        scrolled += 1

    descriptions = load_json(DESCRIPTIONS_FILE, {}) or {}
    checkpoint = load_json(CHECKPOINT_FILE, {}) or {}
    pilot = load_json(PILOT_SOURCES_FILE, None)

    print()
    print(f"Collection ..........  {COLLECTION_NAME}")
    print(f"Total chunks ........  {total}")
    print(f"Target content_kinds   {sorted(TARGET_CONTENT_KINDS)}")
    print(f"Target chunks .......  {scrolled}")
    for k, v in per_kind.most_common():
        print(f"  {k:25s} {v:>7}")
    print()
    print(f"Descriptions on disk:  {len(descriptions)}")
    remaining = scrolled - len(descriptions)
    pct = 100 * len(descriptions) / scrolled if scrolled else 0.0
    print(f"Progress ............  {pct:.1f}%  ({remaining} remaining)")
    if checkpoint:
        last = checkpoint.get("last_save_at")
        if last:
            age_min = (time.time() - last) / 60
            print(f"Last checkpoint .....  {age_min:.0f} min ago "
                  f"({checkpoint.get('generated_count')} generated)")
    if pilot:
        print(f"Pilot sources file ..  {len(pilot.get('sources', []))} sources, "
              f"{pilot.get('chunk_count', '?')} chunks")


def cmd_select_pilot(args) -> None:
    """Run baseline retrieval over synthetic eval, collect top-15 sources, save list."""
    print("📥 Loading synthetic eval queries...")
    synth_path = ROOT / "eval" / "synthetic_questions.json"
    if not synth_path.exists():
        print(f"❌ {synth_path} not found")
        sys.exit(1)
    with open(synth_path, "r", encoding="utf-8") as f:
        synth = json.load(f)
    queries = [q.get("question") or q.get("query") or "" for q in synth]
    queries = [q for q in queries if q]
    print(f"   {len(queries)} queries")

    print("🔄 Loading models + running baseline retrieval (this imports config.py)...")
    # This import is heavy; keep it inside the function so --stats stays lightweight.
    from search import search_documents_baseline

    client = get_qdrant_client()
    hit_sources: Counter = Counter()
    t0 = time.time()
    for i, q in enumerate(queries, 1):
        try:
            docs = search_documents_baseline(q, n_results=15)
            for d in docs:
                src = d.get("source") or ""
                if src:
                    hit_sources[src] += 1
        except Exception as e:
            print(f"   [{i}] failed: {e}")
        if i % 25 == 0:
            elapsed = time.time() - t0
            print(f"   [{i}/{len(queries)}] elapsed {elapsed:.0f}s, "
                  f"unique sources so far: {len(hit_sources)}", flush=True)

    # Count target chunks belonging to these sources
    print("🔎 Counting target chunks per hit source...")
    source_set = set(hit_sources)
    chunk_count = 0
    per_source_chunks: Counter = Counter()
    for pid, payload in scroll_target_chunks(client):
        src = payload.get("source") or ""
        if src in source_set:
            chunk_count += 1
            per_source_chunks[src] += 1

    out = {
        "generated_at": time.time(),
        "n_queries": len(queries),
        "sources": sorted(source_set),
        "source_hit_counts": dict(hit_sources.most_common()),
        "source_chunk_counts": dict(per_source_chunks.most_common()),
        "chunk_count": chunk_count,
    }
    atomic_write_json(PILOT_SOURCES_FILE, out)
    print(f"✅ Wrote {PILOT_SOURCES_FILE.name}")
    print(f"   Sources: {len(source_set)}   chunks in pilot: {chunk_count}")
    print(f"   Next: python contextual_index.py --generate --pilot")


def _load_pilot_source_set() -> set[str] | None:
    pilot = load_json(PILOT_SOURCES_FILE, None)
    if not pilot:
        return None
    return set(pilot.get("sources") or [])


def cmd_generate(args) -> None:
    state = GenState()

    pilot_sources = _load_pilot_source_set() if args.pilot else None
    if args.pilot:
        if not pilot_sources:
            print(f"❌ --pilot requested but {PILOT_SOURCES_FILE.name} missing or empty")
            print("   Run --select-pilot first")
            sys.exit(1)
        print(f"🎯 Pilot mode: {len(pilot_sources)} whitelisted sources")

    print(f"🔄 Building doc-text map...")
    doc_map = build_doc_text_map()
    print(f"   {len(doc_map)} documents indexed")

    print(f"🔄 Connecting to Qdrant at {QDRANT_URL}...")
    client = get_qdrant_client()

    # Collect work list first so we can show accurate ETA
    print(f"🔎 Scanning target chunks...")
    work: list[tuple[str, str, str]] = []  # (pid, doc_text, chunk_text)
    for pid, payload in scroll_target_chunks(client, limit_total=args.limit):
        if state.has(pid):
            state.stats["skipped_existing"] += 1
            continue
        src = payload.get("source") or ""
        if pilot_sources is not None and src not in pilot_sources:
            continue
        doc_key = derive_doc_key(payload)
        doc_text = doc_map.get(doc_key or "", "")
        chunk_text = payload.get("text") or ""
        if not chunk_text:
            continue
        if not doc_text:
            # Fall back to chunk as its own "document" so the prompt still makes sense.
            doc_text = chunk_text
            state.stats.setdefault("doc_fallback", 0)
            state.stats["doc_fallback"] += 1
        work.append((pid, doc_text, chunk_text))

    total = len(work)
    already = state.stats["skipped_existing"]
    print(f"   To generate: {total}   already done: {already}")
    if total == 0:
        print("   Nothing to do.")
        state.maybe_flush(force=True)
        return

    # Install SIGINT handler that flushes before exit.
    def _sigint(_sig, _frame):
        print("\n⚠ SIGINT — flushing descriptions + checkpoint...", flush=True)
        state.maybe_flush(force=True)
        print(f"   Saved {len(state.descriptions)} descriptions. Exit.")
        sys.exit(130)
    signal.signal(signal.SIGINT, _sigint)

    watchdog = Watchdog()
    start = time.time()
    processed = 0

    def worker(item):
        pid, doc_text, chunk_text = item
        desc, latency = call_ollama(doc_text, chunk_text, watchdog)
        return pid, desc, latency

    print(f"🤖 Generating with {args.workers} parallel workers ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, w): w for w in work}
        for fut in as_completed(futures):
            pid, desc, latency = fut.result()
            processed += 1
            if desc:
                state.add(pid, desc, latency)
            else:
                state.record_fail()

            state.maybe_flush()

            if processed % STATS_EVERY == 0 or processed == total:
                elapsed = time.time() - start
                rate = processed / elapsed if elapsed > 0 else 0
                avg = state.stats["total_seconds"] / max(1, state.stats["generated"])
                eta_s = (total - processed) / rate if rate > 0 else 0
                wd = watchdog.stats()
                print(
                    f"[{processed}/{total}] "
                    f"{100*processed/total:.1f}%  "
                    f"elapsed {elapsed/60:.1f}m  "
                    f"rate {rate:.2f}/s  "
                    f"avg {avg:.1f}s/q  "
                    f"roll {wd['rolling_avg']:.1f}s  "
                    f"fail {state.stats['failed']}  "
                    f"ETA {eta_s/60:.0f}m",
                    flush=True,
                )

    state.maybe_flush(force=True)
    elapsed = time.time() - start
    g = state.stats
    print()
    print(f"✅ Done in {elapsed/60:.1f}m")
    print(f"   generated:  {g['generated']}")
    print(f"   failed:     {g['failed']}")
    print(f"   skipped existing (already in file): {already}")
    print(f"   slowest:    {g['slowest_latency']:.1f}s  ({g['slowest_id']})")
    print(f"   saved to:   {DESCRIPTIONS_FILE.name}")


def cmd_apply(args) -> None:
    """Re-embed + upsert only the chunks that have a description.

    Minimal-scope path: load descriptions, scroll Qdrant, for every target chunk
    whose point_id is in descriptions, build new text (prepend_context), re-embed
    dense via BGE API, re-compute sparse/sparse_lemma locally, upsert-in-place.

    This avoids a full pipeline rebuild (no scrape, no chunking) so pilot
    iteration is minutes instead of hours.
    """
    descriptions = load_json(DESCRIPTIONS_FILE, {}) or {}
    if not descriptions:
        print(f"❌ {DESCRIPTIONS_FILE.name} empty — run --generate first")
        sys.exit(1)
    print(f"📝 {len(descriptions)} descriptions loaded")

    pilot_sources = _load_pilot_source_set() if args.pilot else None
    if args.pilot and not pilot_sources:
        print(f"❌ --pilot requested but {PILOT_SOURCES_FILE.name} missing")
        sys.exit(1)

    # Import the chunking helper (no config.py side-effects).
    from chunking import prepend_context

    # Load local models (BGE via requests to API; sparse via fastembed locally)
    from fastembed import SparseTextEmbedding
    from text_utils import lemmatize_text
    from constants import SPARSE_MODEL_NAME
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

    from qdrant_client.models import PointStruct, SparseVector as QSparseVector

    client = get_qdrant_client()

    print("🔎 Collecting chunks to update...")
    to_update: list[tuple[str, dict, str]] = []  # (point_id, payload, new_text)
    for pid, payload in scroll_target_chunks(client):
        if pid not in descriptions:
            continue
        if pilot_sources is not None and (payload.get("source") or "") not in pilot_sources:
            continue
        new_text = prepend_context(payload.get("text") or "", descriptions[pid])
        to_update.append((pid, payload, new_text))

    print(f"   {len(to_update)} chunks will be re-embedded + upserted")
    if not to_update:
        return

    bge_headers = {"X-API-Key": BGE_API_KEY} if BGE_API_KEY else {}

    def bge_embed_batch(texts: list[str]) -> list[list[float]]:
        # Response shape matches the FastAPI server at deploy/bge_api_server.py:
        #   {"embeddings": [[...], ...], "sparse": [...], "dim": 1024, "model": "..."}
        # We use only "embeddings" here; sparse from BGE is currently discarded
        # (see memory: project_bge_sparse_wasted.md).
        for attempt in range(3):
            try:
                r = requests.post(
                    BGE_API_URL,
                    json={"texts": texts, "return_sparse": False},
                    headers=bge_headers,
                    timeout=300,
                )
                if r.status_code == 401:
                    raise RuntimeError("BGE API 401 Unauthorized — check BGE_API_KEY in .env")
                r.raise_for_status()
                return r.json()["embeddings"]
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"   ⚠ BGE attempt {attempt+1} failed: {e}, retrying...")
                time.sleep(2 ** attempt)
        return []

    BATCH = 4
    t0 = time.time()
    for i in range(0, len(to_update), BATCH):
        batch = to_update[i:i + BATCH]
        texts = [t for _, _, t in batch]

        t_bge = time.time()
        dense_vecs = bge_embed_batch(texts)
        t_sp = time.time()
        sparse_vecs = list(sparse_model.embed(texts))
        t_lem = time.time()
        sparse_lemma_vecs = list(sparse_model.embed([lemmatize_text(t) for t in texts]))
        t_done = time.time()
        print(f"   batch timing: bge={t_sp-t_bge:.1f}s sparse={t_lem-t_sp:.1f}s lemma={t_done-t_lem:.1f}s", flush=True)

        points = []
        for j, (pid, payload, new_text) in enumerate(batch):
            sp = sparse_vecs[j]
            spl = sparse_lemma_vecs[j]
            new_payload = dict(payload)
            new_payload["text"] = new_text
            new_payload["has_context_prefix"] = True
            points.append(PointStruct(
                id=pid,
                vector={
                    "dense": dense_vecs[j],
                    "sparse": QSparseVector(
                        indices=sp.indices.tolist(),
                        values=sp.values.tolist(),
                    ),
                    "sparse_lemma": QSparseVector(
                        indices=spl.indices.tolist(),
                        values=spl.values.tolist(),
                    ),
                },
                payload=new_payload,
            ))

        # Upsert with retry
        for attempt in range(3):
            try:
                client.upsert(collection_name=COLLECTION_NAME, points=points)
                break
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"   ⚠ upsert attempt {attempt+1} failed: {e}, retrying...")
                time.sleep(2 ** attempt)

        done = i + len(batch)
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        eta = (len(to_update) - done) / rate if rate > 0 else 0
        print(f"   [{done}/{len(to_update)}] {100*done/len(to_update):.1f}%  "
              f"rate {rate:.1f}/s  ETA {eta/60:.1f}m", flush=True)

    print(f"✅ Applied {len(to_update)} chunks in {(time.time()-t0)/60:.1f}m")
    print(f"   Next: python eval/compare_variants.py --log")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_mutually_exclusive_group(required=True)
    sub.add_argument("--stats", action="store_true",
                     help="Show target counts and progress")
    sub.add_argument("--select-pilot", action="store_true",
                     help="Pick pilot sources via baseline retrieval over synthetic eval")
    sub.add_argument("--generate", action="store_true",
                     help="Generate contextual descriptions via Ollama")
    sub.add_argument("--apply", action="store_true",
                     help="Re-embed prefixed chunks + upsert")

    parser.add_argument("--pilot", action="store_true",
                        help="Restrict --generate/--apply to sources in contextual_pilot_sources.json")
    parser.add_argument("--workers", type=int, default=2,
                        help="Parallel Ollama workers (default 2 — sweet spot "
                             "on school Ollama per benchmark 2026-04-11)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Hard cap on number of chunks to process")

    args = parser.parse_args()
    if args.stats:
        cmd_stats(args)
    elif args.select_pilot:
        cmd_select_pilot(args)
    elif args.generate:
        cmd_generate(args)
    elif args.apply:
        cmd_apply(args)


if __name__ == "__main__":
    main()
