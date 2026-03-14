#!/usr/bin/env python3
"""Debug why programme pinning is (or isn't) triggering."""
import sys, io, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

print("Loading bot modules...")
from rag_chatbot import (
    _FAI_PROGRAMS, _query_program, _extract_program,
    search_documents, client, COLLECTION_NAME,
    MAX_PER_PROGRAM,
)
from qdrant_client.models import FusionQuery, Fusion, Prefetch, SparseVector
from rag_chatbot import embedding_model, sparse_model, expand_query, _prepare_bm25_query

print(f"\n=== _FAI_PROGRAMS ({len(_FAI_PROGRAMS)}) ===")
for p in _FAI_PROGRAMS:
    print(f"  {p!r}")

QUERIES = [
    "Jaké předměty jsou v 1. ročníku bakalářského studia softwarového inženýrství?",
    "Jaké jsou povinné předměty v 1. ročníku bakalářského studia pro obor softwarové inženýrství?",
    "Jaké jsou povivnné předměty v 1. ročníku bakalářského studia sotftwarového inženýrství?",
]

for q in QUERIES:
    print(f"\n{'='*60}")
    print(f"Query: {q}")
    matched = _query_program(q)
    print(f"_query_program → {matched!r}")

    if matched:
        # Run the actual search and trace the pinning
        dense_query = expand_query(q)
        dense_vec   = embedding_model.encode([dense_query]).tolist()[0]
        bm25_query  = _prepare_bm25_query(q)
        sparse_vec  = list(sparse_model.embed([bm25_query]))[0]

        results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                Prefetch(query=dense_vec, using="dense", limit=300),
                Prefetch(
                    query=SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist(),
                    ),
                    using="sparse", limit=500,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=160,
            with_payload=True,
        )
        print(f"RRF pool size: {len(results.points)}")

        # Count SWI docs in pool
        swi_in_pool = [
            pt for pt in results.points
            if matched in _extract_program(pt.payload.get('title', '')).lower()
        ]
        print(f"SWI docs in pool: {len(swi_in_pool)}")
        for i, pt in enumerate(swi_in_pool[:5], 1):
            print(f"  {i}. rank={results.points.index(pt)+1}  src={pt.payload.get('source','')}  title={pt.payload.get('title','')[:70]!r}")
    else:
        print("  ⚠ No programme matched — pinning will NOT trigger")
        # Show which tokens failed
        import re
        q_tokens = set(re.split(r'\W+', q.lower()))
        print(f"  Query tokens: {sorted(t for t in q_tokens if len(t)>2)}")
        for prog in _FAI_PROGRAMS:
            prog_tokens = [t for t in re.split(r'\W+', prog) if len(t) > 3]
            match_results = []
            for t in prog_tokens:
                stem = t[:7]
                matched_tok = next((qt for qt in q_tokens if qt.startswith(stem)), None)
                match_results.append((t, stem, matched_tok))
            all_match = all(m[2] is not None for m in match_results)
            if any(m[2] is not None for m in match_results):
                print(f"  Prog {prog!r}: {match_results} → {'MATCH' if all_match else 'PARTIAL'}")
