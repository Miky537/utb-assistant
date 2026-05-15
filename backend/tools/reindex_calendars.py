#!/usr/bin/env python3
"""Scoped reindex of academic-calendar PDFs after Sprint 19 chunking fix.

Deletes existing `content_kind == 'calendar_event'` chunks, re-runs the
ingest pipeline for the 11 calendar PDFs only, leaves the other ~104K
chunks untouched.

Usage:
    .venv/bin/python backend/tools/reindex_calendars.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import warnings
warnings.filterwarnings("ignore")

from qdrant_client.models import Filter, FieldCondition, MatchValue


def main():
    from backend.config import client, COLLECTION_NAME, embedding_model, sparse_model
    from backend.ingest.pdf_extraction import _process_one_pdf, build_pdf_url_map, _DEFAULT_PDF_URLS_FILE
    from backend.ingest.text_utils import _is_calendar_pdf
    from backend.ingest.update_pipeline import process_documents

    pdf_dir = Path('/home/kopcil_misa/utb-assistant/backend/data/downloaded_pdfs/')
    print(f"=== Sprint 19: scoped calendar reindex ===\n")
    print(f"Qdrant: {COLLECTION_NAME}")
    print(f"PDF dir: {pdf_dir}\n")

    # Step 1: count + delete existing calendar_event chunks.
    flt = Filter(must=[FieldCondition(key='content_kind', match=MatchValue(value='calendar_event'))])
    old_ids = []
    offset = None
    while True:
        pts, offset = client.scroll(collection_name=COLLECTION_NAME, scroll_filter=flt, limit=500, offset=offset, with_payload=False, with_vectors=False)
        old_ids.extend(p.id for p in pts)
        if offset is None or not pts:
            break
    print(f"Existing calendar_event chunks: {len(old_ids)}")
    if old_ids:
        client.delete(collection_name=COLLECTION_NAME, points_selector=old_ids)
        print(f"  deleted {len(old_ids)} chunks")

    # Step 2: load calendar PDFs only.
    url_map = build_pdf_url_map(_DEFAULT_PDF_URLS_FILE)
    pdf_files = sorted(pdf_dir.glob('*.pdf'))
    docs = []
    for pdf_path in pdf_files:
        tasks = (pdf_path, url_map.get(pdf_path.name, ''))
        result = _process_one_pdf(tasks)
        if not result:
            continue
        d = result[0]
        if _is_calendar_pdf(d.get('title', '')):
            docs.extend(result)
    print(f"\nCalendar PDFs loaded: {len(docs)} documents")
    for d in docs:
        rows = d.get('calendar_rows') or []
        print(f"  {d.get('source','?')[:50]}  ay={d.get('academic_year','-')}  rows={len(rows)}")

    if not docs:
        print("No calendar docs found — aborting.")
        return

    # Step 3: run normal pipeline with empty existing_hashes (forces upsert of all new chunks).
    print(f"\nRe-ingesting...")
    added, updated, skipped, _ = process_documents(
        docs, embedding_model, sparse_model, client, COLLECTION_NAME, existing_hashes={},
    )
    print(f"\nadded={added}  updated={updated}  skipped={skipped}")

    # Step 4: verify new count.
    new_count = 0
    offset = None
    while True:
        pts, offset = client.scroll(collection_name=COLLECTION_NAME, scroll_filter=flt, limit=500, offset=offset, with_payload=False, with_vectors=False)
        new_count += len(pts)
        if offset is None or not pts:
            break
    print(f"\nPost-reindex calendar_event count: {new_count}")
    if new_count < 100:
        print(f"WARNING: < 100 chunks — extractor may have mis-fired. Investigate before declaring success.")
    else:
        print(f"OK ({new_count} >= 100 expected band)")


if __name__ == '__main__':
    main()
