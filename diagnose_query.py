#!/usr/bin/env python3
"""
Diagnostic: checks if mdocs_31138.pdf is indexed and what the retrieval returns
for the Software Engineering mandatory subjects query.

Run with the bot CLOSED (Qdrant lock must be free).
"""
import os
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition, Filter, FusionQuery, Fusion,
    MatchValue, Prefetch, SparseVector
)
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

COLLECTION = "fai_utb"
QUERY = "Jaké má povinné předměty studijní program Softwarové inženýrství s prezenční formou studia?"

qdrant_url = os.getenv("QDRANT_URL")
if qdrant_url:
    client = QdrantClient(url=qdrant_url)
    print(f"Qdrant: server ({qdrant_url})")
else:
    client = QdrantClient(path="qdrant_database")
    print("Qdrant: local file")

total = client.count(collection_name=COLLECTION).count
print(f"DB total chunks: {total}\n")

# ── 1. Is mdocs_31138 in the DB? ─────────────────────────────────────────────
results, _ = client.scroll(
    collection_name=COLLECTION,
    scroll_filter=Filter(must=[
        FieldCondition(key="source", match=MatchValue(value="mdocs_31138.pdf"))
    ]),
    with_payload=True,
    with_vectors=False,
    limit=5,
)
print(f"=== mdocs_31138.pdf in DB: {len(results)} chunks ===")
for r in results:
    print(f"  title:     {r.payload.get('title','')}")
    print(f"  text[:200]: {r.payload.get('text','')[:200]}")
    print()

if not results:
    print("❌ NOT INDEXED — run update_pipeline.py first.\n")
    exit()

# ── 2. Retrieval test ─────────────────────────────────────────────────────────
print("=== Loading models for retrieval test ===")
dense_model  = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

dense_vec  = dense_model.encode([QUERY]).tolist()[0]
sparse_vec = list(sparse_model.embed([QUERY]))[0]

hits = client.query_points(
    collection_name=COLLECTION,
    prefetch=[
        Prefetch(query=dense_vec, using="dense", limit=50),
        Prefetch(
            query=SparseVector(
                indices=sparse_vec.indices.tolist(),
                values=sparse_vec.values.tolist()
            ),
            using="sparse", limit=50,
        ),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=36,
    with_payload=True,
)

print(f"\n=== Top 36 RRF results for query ===")
print(f"Query: {QUERY}\n")
found_31138 = False
for i, p in enumerate(hits.points, 1):
    src   = p.payload.get("source", "")
    title = p.payload.get("title", "")[:60]
    is_target = "31138" in src
    flag = " ← TARGET" if is_target else ""
    print(f"{i:2}. score={p.score:.4f}  source={src}  title={title!r}{flag}")
    if is_target:
        found_31138 = True
        print(f"    text: {p.payload.get('text','')[:200]}")

if not found_31138:
    print("\n❌ mdocs_31138.pdf NOT in top 36 results — retrieval fails.")
else:
    print("\n✅ mdocs_31138.pdf appears in retrieval results.")
