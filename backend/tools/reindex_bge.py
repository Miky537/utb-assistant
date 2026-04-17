#!/usr/bin/env python3
"""
Re-index all chunks from fai_utb into fai_utb_bge using BGE-M3 embeddings.

Reads existing chunks (payload + sparse vectors) from the source collection,
re-embeds dense vectors via the remote BGE-M3 API, and writes to a new collection.
Sparse and sparse_lemma vectors are copied as-is.

Features:
  - Checkpoint file for crash recovery (resumes where it left off)
  - Pre-batch health checks for ngrok stability
  - Response time monitoring with adaptive backoff
  - Per-batch error handling (logs failures, continues)

Usage:
    python tools/reindex_bge.py                     # resume from checkpoint
    python tools/reindex_bge.py --reset-checkpoint  # start fresh
    python tools/reindex_bge.py --batch-size 16     # smaller batches
    python tools/reindex_bge.py --api-url <url>     # override API URL
"""
import argparse
import json
import os
import sys
import time

# Fix Windows console encoding
if sys.platform == "win32" and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pathlib import Path

# Load .env
_env_path = Path(__file__).parent.parent.parent / '.env'
if _env_path.exists():
    for _line in _env_path.read_text(encoding='utf-8').splitlines():
        _line = _line.strip()
        if _line and not _line.startswith('#') and '=' in _line:
            _k, _v = _line.split('=', 1)
            os.environ.setdefault(_k.strip(), _v.strip())

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, PointStruct, ScalarQuantization, ScalarQuantizationConfig, ScalarType,
    SparseIndexParams, SparseVector, SparseVectorParams, VectorParams,
)

from backend.constants import (
    COLLECTION_NAME, DENSE_VECTOR_SIZE,
    BGE_M3_API_BATCH_SIZE,
)
from backend.bge_client import BgeM3Embedder

PROJECT_DIR = Path(__file__).parent.parent.parent
CHECKPOINT_FILE = PROJECT_DIR / ".bge_reindex_checkpoint.json"

# How long to wait when endpoint is down before retrying
HEALTH_CHECK_WAIT = 30       # seconds
HEALTH_CHECK_MAX_RETRIES = 5
# Pause if N consecutive batches fail
CONSECUTIVE_FAIL_PAUSE = 60  # seconds
CONSECUTIVE_FAIL_THRESHOLD = 3


def load_checkpoint() -> set[str]:
    """Load set of already-processed point IDs from checkpoint file."""
    if CHECKPOINT_FILE.exists():
        data = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        return set(data.get("processed_ids", []))
    return set()


def save_checkpoint(processed_ids: set[str]):
    """Save processed point IDs to checkpoint file."""
    CHECKPOINT_FILE.write_text(
        json.dumps({"processed_ids": list(processed_ids)}, ensure_ascii=False),
        encoding="utf-8",
    )


def create_bge_collection(client: QdrantClient, collection_name: str):
    """Create the BGE-M3 collection with same schema as the source."""
    existing = [c.name for c in client.get_collections().collections]

    if collection_name in existing:
        count = client.count(collection_name=collection_name).count
        print(f"  Collection {collection_name} already exists ({count} points)")
        return

    print(f"  Creating collection: {collection_name}")
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(size=DENSE_VECTOR_SIZE, distance=Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse":       SparseVectorParams(index=SparseIndexParams()),
            "sparse_lemma": SparseVectorParams(index=SparseIndexParams()),
        },
        quantization_config=ScalarQuantization(
            scalar=ScalarQuantizationConfig(
                type=ScalarType.INT8,
                always_ram=True,
            ),
        ),
    )
    print(f"  Collection {collection_name} created")


def scroll_all_points(client: QdrantClient, collection_name: str):
    """Yield all points from the source collection with payload + sparse vectors."""
    offset = None
    while True:
        results, offset = client.scroll(
            collection_name=collection_name,
            with_payload=True,
            with_vectors=["sparse", "sparse_lemma"],
            limit=100,
            offset=offset,
        )
        yield from results
        if offset is None:
            break


def wait_for_endpoint(embedder: BgeM3Embedder) -> bool:
    """Wait for BGE-M3 endpoint to become available. Returns True if available."""
    for attempt in range(HEALTH_CHECK_MAX_RETRIES):
        if embedder.is_available():
            return True
        wait = HEALTH_CHECK_WAIT
        print(f"    Endpoint unreachable, waiting {wait}s (attempt {attempt+1}/{HEALTH_CHECK_MAX_RETRIES})...")
        time.sleep(wait)
    return False


def main():
    parser = argparse.ArgumentParser(description="Re-index chunks with BGE-M3 embeddings")
    parser.add_argument("--reset-checkpoint", action="store_true", help="Start fresh, ignore checkpoint")
    parser.add_argument("--batch-size", type=int, default=BGE_M3_API_BATCH_SIZE, help="Texts per API call")
    parser.add_argument("--api-url", help="Override BGE-M3 API URL")
    parser.add_argument("--target", default=COLLECTION_NAME, help="Target collection name")
    args = parser.parse_args()

    # Init
    qdrant_url = os.getenv("QDRANT_URL")
    if not qdrant_url:
        print("QDRANT_URL not set!")
        sys.exit(1)

    client = QdrantClient(url=qdrant_url)
    embedder = BgeM3Embedder(api_url=args.api_url)

    # Health check
    print("Checking BGE-M3 API...")
    if not embedder.is_available():
        print("BGE-M3 API is not reachable! Check the URL and try again.")
        sys.exit(1)
    print(f"  API OK (latency: {embedder.last_latency:.2f}s)")

    # Source collection info
    source_count = client.count(collection_name=COLLECTION_NAME).count
    print(f"Source collection: {COLLECTION_NAME} ({source_count} points)")

    # Create target collection
    create_bge_collection(client, args.target)

    # Load checkpoint
    if args.reset_checkpoint and CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
        print("Checkpoint reset")

    processed_ids = load_checkpoint()
    print(f"Checkpoint: {len(processed_ids)} points already processed")
    remaining = source_count - len(processed_ids)
    est_batches = remaining // args.batch_size + 1
    print(f"Remaining: ~{remaining} points (~{est_batches} batches)")

    # Estimate time
    # Benchmark showed 50 texts in 6.8s via API, so ~0.14s per text
    est_seconds = remaining * 0.14
    print(f"Estimated time: ~{est_seconds/60:.0f} minutes")

    # Scroll source and collect points
    print("\nScrolling source collection...")
    all_points = []
    for point in scroll_all_points(client, COLLECTION_NAME):
        pid = str(point.id)
        if pid not in processed_ids:
            all_points.append(point)

    print(f"  Loaded {len(all_points)} unprocessed points")

    if not all_points:
        print("Nothing to do!")
        return

    # Process in batches
    batch_size = args.batch_size
    total_batches = (len(all_points) + batch_size - 1) // batch_size
    consecutive_fails = 0
    latencies = []
    processed_count = 0
    failed_ids = []

    print(f"\nProcessing {len(all_points)} points in {total_batches} batches of {batch_size}...")
    t_start = time.perf_counter()

    for batch_idx in range(total_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(all_points))
        batch_points = all_points[batch_start:batch_end]

        # Pre-batch health check (after consecutive failures or periodically)
        if consecutive_fails > 0 or batch_idx % 50 == 0:
            if not wait_for_endpoint(embedder):
                print(f"\n  Endpoint down, skipping batch {batch_idx+1}")
                failed_ids.extend(str(p.id) for p in batch_points)
                consecutive_fails += 1
                if consecutive_fails >= CONSECUTIVE_FAIL_THRESHOLD:
                    print(f"  {consecutive_fails} consecutive failures, pausing {CONSECUTIVE_FAIL_PAUSE}s...")
                    time.sleep(CONSECUTIVE_FAIL_PAUSE)
                continue

        try:
            # Extract texts — no prefix for BGE-M3
            texts = [p.payload.get("text", "") or "" for p in batch_points]

            # Embed via API
            t0 = time.perf_counter()
            dense_vecs = embedder.encode(texts)
            batch_latency = time.perf_counter() - t0
            latencies.append(batch_latency)

            # Build PointStructs with new dense + original sparse vectors
            points_to_upsert = []
            for point, dense_vec in zip(batch_points, dense_vecs):
                vectors = {"dense": dense_vec}

                # Copy sparse vectors from source
                if hasattr(point, 'vector') and point.vector:
                    if "sparse" in point.vector:
                        sv = point.vector["sparse"]
                        if isinstance(sv, dict):
                            vectors["sparse"] = SparseVector(indices=sv["indices"], values=sv["values"])
                        else:
                            vectors["sparse"] = sv
                    if "sparse_lemma" in point.vector:
                        sv = point.vector["sparse_lemma"]
                        if isinstance(sv, dict):
                            vectors["sparse_lemma"] = SparseVector(indices=sv["indices"], values=sv["values"])
                        else:
                            vectors["sparse_lemma"] = sv

                points_to_upsert.append(PointStruct(
                    id=point.id,
                    vector=vectors,
                    payload=point.payload,
                ))

            # Upsert to target collection
            client.upsert(collection_name=args.target, points=points_to_upsert)

            # Update checkpoint
            for p in batch_points:
                processed_ids.add(str(p.id))
            processed_count += len(batch_points)
            consecutive_fails = 0

            # Save checkpoint every 10 batches
            if (batch_idx + 1) % 10 == 0:
                save_checkpoint(processed_ids)

            # Progress report
            elapsed = time.perf_counter() - t_start
            avg_latency = sum(latencies[-20:]) / len(latencies[-20:])
            rate = processed_count / elapsed if elapsed > 0 else 0
            eta = (len(all_points) - processed_count) / rate if rate > 0 else 0

            print(f"  [{batch_idx+1}/{total_batches}] "
                  f"{processed_count}/{len(all_points)} points "
                  f"| batch: {batch_latency:.1f}s "
                  f"| avg: {avg_latency:.1f}s "
                  f"| rate: {rate:.0f}/s "
                  f"| ETA: {eta/60:.0f}min",
                  end="\r")

            # Warn if latency spikes
            if len(latencies) > 5:
                baseline_latency = sum(latencies[:5]) / 5
                if avg_latency > baseline_latency * 3:
                    print(f"\n  WARNING: latency spike ({avg_latency:.1f}s vs baseline {baseline_latency:.1f}s)")

        except Exception as e:
            print(f"\n  Batch {batch_idx+1} failed: {e}")
            failed_ids.extend(str(p.id) for p in batch_points)
            consecutive_fails += 1
            if consecutive_fails >= CONSECUTIVE_FAIL_THRESHOLD:
                print(f"  {consecutive_fails} consecutive failures, pausing {CONSECUTIVE_FAIL_PAUSE}s...")
                time.sleep(CONSECUTIVE_FAIL_PAUSE)

    # Final checkpoint save
    save_checkpoint(processed_ids)

    # Summary
    elapsed = time.perf_counter() - t_start
    target_count = client.count(collection_name=args.target).count
    print(f"\n\n{'='*60}")
    print(f"Re-indexing complete!")
    print(f"  Source: {source_count} points ({COLLECTION_NAME})")
    print(f"  Target: {target_count} points ({args.target})")
    print(f"  Processed this run: {processed_count}")
    print(f"  Failed: {len(failed_ids)}")
    print(f"  Time: {elapsed/60:.1f} minutes")
    if latencies:
        print(f"  Avg batch latency: {sum(latencies)/len(latencies):.2f}s")
    if failed_ids:
        print(f"\n  Failed point IDs saved to .bge_reindex_failed.json")
        (PROJECT_DIR / ".bge_reindex_failed.json").write_text(
            json.dumps(failed_ids, ensure_ascii=False), encoding="utf-8")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
