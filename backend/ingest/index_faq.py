#!/usr/bin/env python3
"""Index FAQ YAMLs into a dedicated Qdrant collection (dense-only)."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from backend.constants import DENSE_VECTOR_SIZE, FAQ_COLLECTION_NAME
from backend.ingest.faq_loader import load_faq_yaml, validate_payload
from backend.ingest.update_pipeline import stable_uuid

_FAQ_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "faq"


def _get_or_create_collection(client: QdrantClient, name: str) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if name not in existing:
        print(f"🆕 Vytvářím kolekci {name}")
        client.create_collection(
            collection_name=name,
            vectors_config={
                "dense": VectorParams(size=DENSE_VECTOR_SIZE, distance=Distance.COSINE),
            },
        )
    else:
        print(f"✅ Připojeno ke kolekci {name}")


def build_points(data: dict, embedder) -> list[PointStruct]:
    """Assemble a Qdrant PointStruct per variant for one FAQ entry."""
    cid = data["canonical_id"]
    texts = list(data["variants"])
    embs = embedder.encode(texts).tolist() if texts else []
    points = []
    for i, (variant, vec) in enumerate(zip(texts, embs)):
        payload = {
            "canonical_id":       cid,
            "canonical_question": data["canonical_question"],
            "variant_text":       variant,
            "canonical_answer":   data["canonical_answer"],
            "category":           data["category"],
            "source_urls":        list(data["source_urls"]),
            "last_validated_at":  data["last_validated_at"],
            "version":            data["version"],
        }
        points.append(PointStruct(
            id=stable_uuid(f"{cid}__{i:02d}"),
            vector={"dense": vec},
            payload=payload,
        ))
    return points


def main():
    ap = argparse.ArgumentParser(description="Indexuj FAQ YAMLy do Qdrant.")
    ap.add_argument("--collection", default=FAQ_COLLECTION_NAME)
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--faq-dir", type=Path, default=_FAQ_DIR)
    args = ap.parse_args()

    qdrant_url = os.getenv("QDRANT_URL")
    if not qdrant_url:
        print("❌ QDRANT_URL není nastavena")
        sys.exit(1)
    client = QdrantClient(url=qdrant_url, timeout=60)

    if args.reset:
        try:
            client.delete_collection(args.collection)
            print(f"🗑️  Smazána kolekce {args.collection}")
        except Exception:
            pass
    _get_or_create_collection(client, args.collection)

    # Defer BGE import to keep test import light
    from backend.bge_client import BgeM3Embedder
    embedder = BgeM3Embedder()
    yamls = sorted(args.faq_dir.glob("*.yaml"))
    print(f"📄 Načítám {len(yamls)} FAQ souborů z {args.faq_dir}")
    total = 0
    for path in yamls:
        data = validate_payload(load_faq_yaml(path))
        if data.get("status") == "needs_verification":
            print(f"   ⚠ {path.name}: needs_verification, přeskakuji")
            continue
        if not data["variants"]:
            print(f"   ⚠ {path.name}: žádné varianty, přeskakuji")
            continue
        points = build_points(data, embedder)
        client.upsert(collection_name=args.collection, points=points)
        total += len(points)
        print(f"   ✅ {path.name}: {len(points)} bodů")
    n = client.count(collection_name=args.collection).count
    print(f"\n🎯 Hotovo: indexováno {total} variant; v kolekci {n} bodů celkem")


if __name__ == "__main__":
    main()
