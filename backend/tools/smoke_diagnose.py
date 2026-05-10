#!/usr/bin/env python3
"""Smoke retrieval check: top-3 per query with score, content_kind,
page_category, post_type, published_at. Reads queries from argv (one
per arg), or from stdin (one per line) if no argv. Quiet — no model
load chatter, just the per-query block."""

import argparse
import io
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

_p = argparse.ArgumentParser()
_p.add_argument("queries", nargs="*")
_p.add_argument("--top", type=int, default=3)
_args = _p.parse_args()

queries = _args.queries or [line.strip() for line in sys.stdin if line.strip()]

print("Loading bot...", file=sys.stderr)
from backend.search import search_documents  # noqa: E402
from backend import rag_chatbot  # noqa: F401,E402

for q in queries:
    docs = search_documents(q)
    print(f"\n=== {q!r}")
    for i, d in enumerate(docs[: _args.top], 1):
        src = d.get('source', '')[:60]
        score = d.get('score', 0.0)
        ck = d.get('content_kind', '')
        pc = d.get('page_category', '')
        pt = d.get('post_type', '')
        pub = (d.get('published_at') or '')[:10]
        title = (d.get('title') or '')[:60]
        wp_cats = d.get('wp_categories', []) or []
        cats_short = ','.join(wp_cats)[:50]
        print(f"  [{i}] score={score:.3f}  ck={ck}  pc={pc}  pt={pt}  pub={pub}")
        print(f"      wp_cats=[{cats_short}]")
        print(f"      src={src}")
        print(f"      title={title}")
