#!/usr/bin/env python3
"""
Diagnostics: trace exactly why a query does/doesn't return a target document.
Run with the bot CLOSED (Qdrant lock must be free).
"""
import argparse, sys, os, io, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

_parser = argparse.ArgumentParser(description="Diagnose retrieval for a query")
_parser.add_argument("query", nargs="?", default="Jak přerušit studium na FAI UTB?",
                     help="Query string to diagnose")
_parser.add_argument("--target", "-t", default=None,
                     help="Substring to look for in source URLs (default: derived from query)")
_args = _parser.parse_args()

QUERY      = _args.query
TARGET_DOC = _args.target or ""

print(f"Query  : {QUERY}")
print(f"Target : {TARGET_DOC}")
print()

# ── 1. Import bot (loads models + DB) ────────────────────────────────────────
print("Loading bot...")
from config import (
    _FAI_PROGRAMS, _normalize_match_text,
    client, COLLECTION_NAME, embedding_model, sparse_model,
)
from intent import (
    _query_program, _query_study_year, _query_degree_level,
    _query_asks_subject_list, _extract_program,
    expand_query, _prepare_bm25_query,
)
from authority import (
    _payload_program, _payload_matches_program,
    _payload_matches_study_year, _payload_matches_degree_level,
    _payload_year_start, _candidate_sort_key,
    _load_program_authority_points, _focus_program_candidates,
)
from search import search_documents
# Trigger authority cache init
import rag_chatbot  # noqa: F401
from qdrant_client.models import FusionQuery, Fusion, Prefetch, SparseVector

print()

# ── 2. Query interpretation ───────────────────────────────────────────────────
print("=== Query interpretation ===")
q_program   = _query_program(QUERY)
q_year      = _query_study_year(QUERY)
q_degree    = _query_degree_level(QUERY)
q_subj_list = _query_asks_subject_list(QUERY)
bm25_q      = _prepare_bm25_query(QUERY)
print(f"  _query_program  : {q_program!r}")
print(f"  _query_study_year: {q_year}")
print(f"  _query_degree_level: {q_degree!r}")
print(f"  _query_asks_subject_list: {q_subj_list}")
print(f"  BM25 query: {bm25_q!r}")
print()

# ── 3. Target doc payload ─────────────────────────────────────────────────────
print(f"=== {TARGET_DOC} chunks in DB ===")
target_points = []
offset = None
while True:
    pts, nxt = client.scroll(
        collection_name=COLLECTION_NAME,
        with_payload=True, with_vectors=False, limit=500, offset=offset,
    )
    for pt in pts:
        if TARGET_DOC in pt.payload.get('source', ''):
            target_points.append(pt)
    if nxt is None:
        break
    offset = nxt

print(f"  Found {len(target_points)} chunks")
for pt in target_points[:4]:
    p = pt.payload
    print(f"  --- chunk id={pt.id}")
    print(f"      source       : {p.get('source','')}")
    print(f"      title        : {p.get('title','')[:80]}")
    print(f"      program      : {p.get('program','')!r}")
    print(f"      content_kind : {p.get('content_kind','')!r}")
    print(f"      academic_year_start: {p.get('academic_year_start','')!r}")
    print(f"      source_type  : {p.get('source_type','')!r}")
    print(f"      language     : {p.get('language','')!r}")
    print(f"      text[:100]   : {p.get('text','')[:100]!r}")
    # Test matching functions
    print(f"      _payload_matches_program({q_program!r}): {_payload_matches_program(p, q_program)}")
    print(f"      _payload_matches_study_year({q_year}): {_payload_matches_study_year(p, q_year)}")
    print(f"      _payload_matches_degree_level({q_degree!r}): {_payload_matches_degree_level(p, q_degree)}")
    print(f"      _payload_year_start: {_payload_year_start(p)}")
print()

# ── 4. Authority points ───────────────────────────────────────────────────────
print("=== _load_program_authority_points ===")
auth_points = _load_program_authority_points(QUERY)
print(f"  Returned {len(auth_points)} authority points")
target_in_auth = [i for i, pt in enumerate(auth_points) if TARGET_DOC in pt.payload.get('source', '')]
print(f"  {TARGET_DOC} positions in authority: {target_in_auth or 'NOT FOUND'}")
for i, pt in enumerate(auth_points[:6]):
    p = pt.payload
    is_t = '← TARGET' if TARGET_DOC in p.get('source','') else ''
    print(f"  [{i}] {p.get('source',''):35} prog={p.get('program','')[:30]!r}  yr={_payload_year_start(p)}  ck={p.get('content_kind','')!r}  {is_t}")
print()

# ── 5. Full search_documents result ──────────────────────────────────────────
print("=== search_documents result ===")
docs = search_documents(QUERY)
print(f"  Returned {len(docs)} docs")
target_in_docs = [i for i, d in enumerate(docs) if TARGET_DOC in d.get('source', '')]
print(f"  {TARGET_DOC} positions: {target_in_docs or 'NOT FOUND'}")
print()
for i, d in enumerate(docs):
    is_t = ' ← TARGET' if TARGET_DOC in d.get('source','') else ''
    prog = d.get('program', '') or _extract_program(d.get('title',''))
    print(f"  [{i+1:2}] {d['source'][:50]}  yr={d.get('academic_year','')}  ck={d.get('content_kind','')}{is_t}")
    print(f"       title : {d.get('title','')[:80]}")
    # Show degree contamination signal
    text_short = _normalize_match_text(d.get('text',''))[:300]
    has_bc  = 'bakalarsk' in text_short
    has_mgr = any(m in text_short for m in ('magistersk', 'navazujic'))
    print(f"       bc_in_text={has_bc}  mgr_in_text={has_mgr}")
    print(f"       text : {d.get('text','')[:300].replace(chr(10),' ')!r}")
    print()
