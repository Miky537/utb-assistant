#!/usr/bin/env python3
"""
One-time cleanup: removes study-plan chunks from obsolete programmes
(Inženýrská informatika) that no longer exist at FAI and pollute retrieval.

Run with the bot CLOSED (Qdrant lock must be free).
Safe to run multiple times — already-deleted points are simply not found again.
"""
import os
import re
from qdrant_client import QdrantClient
from qdrant_client.models import PointIdsList

COLLECTION = "fai_utb"

# 1. Programmes that have been entirely superseded — all their chunks are removed.
OBSOLETE_PROGRAMS = [
    "Inženýrská informatika",
]

# 2. Programmes that still exist but have too many old yearly versions.
#    Only the academic years listed below are kept; older versions are deleted.
#    Format: "Programme fragment" → minimum year (last two digits, e.g. 23 = 2023).
KEEP_FROM_YEAR: dict[str, int] = {
    "Informační technologie": 23,   # keep 2023/2024 and 2024/2025 only
}

_YEAR_RE = re.compile(r'Akademick[ýy]\s+rok[:\s]+20(\d\d)')

qdrant_url = os.getenv("QDRANT_URL")
if qdrant_url:
    client = QdrantClient(url=qdrant_url)
    print(f"Qdrant: server ({qdrant_url})")
else:
    client = QdrantClient(path="qdrant_database")
    print("Qdrant: local file")

total_before = client.count(collection_name=COLLECTION).count
print(f"DB chunks before cleanup: {total_before}\n")

# Scroll through all documents and collect IDs to delete
to_delete = []
offset = None
batch = 0

while True:
    results, next_offset = client.scroll(
        collection_name=COLLECTION,
        with_payload=["title"],
        with_vectors=False,
        limit=500,
        offset=offset,
    )
    batch += 1
    print(f"  Batch {batch}: scanned {len(results)} chunks", end="\r")

    for point in results:
        title = point.payload.get("title", "")
        text  = point.payload.get("text",  "")

        # Rule 1: fully obsolete programme → always delete
        if any(prog in title for prog in OBSOLETE_PROGRAMS):
            to_delete.append(point.id)
            continue

        # Rule 2: current programme but old academic year → delete old versions
        for prog_fragment, min_year in KEEP_FROM_YEAR.items():
            if prog_fragment in title:
                m = _YEAR_RE.search(text)
                if m:
                    year = int(m.group(1))   # e.g. 22 from "2022"
                    if year < min_year:
                        to_delete.append(point.id)
                # If no year found in text, keep the chunk (safe default)
                break

    if next_offset is None:
        break
    offset = next_offset

print(f"\n\nFound {len(to_delete)} obsolete chunks to remove.")

if not to_delete:
    print("Nothing to delete.")
else:
    # Delete in batches of 500
    deleted = 0
    for i in range(0, len(to_delete), 500):
        batch_ids = to_delete[i:i + 500]
        client.delete(
            collection_name=COLLECTION,
            points_selector=PointIdsList(points=batch_ids),
        )
        deleted += len(batch_ids)
        print(f"  Deleted {deleted}/{len(to_delete)}...", end="\r")

    print(f"\nDone. Removed {len(to_delete)} chunks.")
    total_after = client.count(collection_name=COLLECTION).count
    print(f"DB chunks after cleanup: {total_after} (was {total_before})")
