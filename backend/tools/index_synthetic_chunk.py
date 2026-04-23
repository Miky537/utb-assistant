#!/usr/bin/env python3
"""One-off helper: index only the synthetic meta-chunk(s) built by
``build_synthetic_chunks()`` in ``update_pipeline.py``. Reuses the full
pipeline machinery (dense+sparse embedding, hash-based skip, upsert) but
skips PDF ingest, web ingest, and study-program scraping so it runs in
seconds instead of minutes. Safe to re-run — hash-cached.
"""
import os
import sys
from pathlib import Path

# Ensure repo root on sys.path so "from backend.X" resolves when run directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

from backend._env import load_env
load_env()

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient

from backend.bge_client import BgeM3Embedder
from backend.constants import COLLECTION_NAME, SPARSE_MODEL_NAME
from backend.ingest.update_pipeline import (
    build_synthetic_chunks,
    get_existing_hashes,
    get_or_create_collection,
    process_documents,
)


def main() -> None:
    qdrant_url = os.getenv("QDRANT_URL")
    if not qdrant_url:
        print("❌ QDRANT_URL není nastaven")
        sys.exit(1)

    print(f"💾 Qdrant: {qdrant_url} / kolekce: {COLLECTION_NAME}")
    client = QdrantClient(url=qdrant_url, timeout=120)
    get_or_create_collection(client, COLLECTION_NAME)

    print("🤖 BGE-M3 embedder...")
    dense_model = BgeM3Embedder()
    if not dense_model.is_available():
        print("⚠️  BGE-M3 API nedostupné — fallback na CPU (pomalé)")
    print("🤖 Sparse (BM25)...")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

    print("\n🔍 Načítám hashe pro synthetic chunky...")
    existing_hashes = get_existing_hashes(client, COLLECTION_NAME)

    docs = build_synthetic_chunks()
    print(f"\n📄 Synthetic docs: {len(docs)}")
    for d in docs:
        print(f"   - {d['id']}: {d['title']}")

    added, updated, skipped, ids = process_documents(
        docs, dense_model, sparse_model,
        client, COLLECTION_NAME, existing_hashes,
    )

    total = client.count(collection_name=COLLECTION_NAME).count
    print("\n" + "=" * 50)
    print(f"  Přidáno:       {added}")
    print(f"  Aktualizováno: {updated}")
    print(f"  Přeskočeno:    {skipped}")
    print(f"  Chunk IDs:     {sorted(ids)}")
    print(f"  Celkem v DB:   {total}")


if __name__ == "__main__":
    main()
