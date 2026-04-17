#!/usr/bin/env python3
"""
Evaluate synthetic questions: does retrieval find the source chunk?

For each synthetic question, run search_documents() and check if the original
source document (that the question was generated from) appears in the results.
This measures recall — can the system retrieve relevant content for questions
it has never seen before?

Usage:
    python eval/run_synthetic_eval.py                  # all questions
    python eval/run_synthetic_eval.py --kind web_page  # filter by content_kind
    python eval/run_synthetic_eval.py --verbose        # show per-query details
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

print("Loading models and DB...")
import warnings
warnings.filterwarnings("ignore")
from backend.config import embedding_model
from backend import search as _search_module
from backend.search import search_documents
_search_module.VERBOSE = False

SYNTHETIC_FILE = os.path.join(os.path.dirname(__file__), "synthetic_questions.json")


def _source_matches(doc: dict, expected_url: str, expected_title: str) -> bool:
    """Check if a retrieved doc matches the expected source (by URL or title substring)."""
    doc_source = str(doc.get("source", "")).lower()
    doc_url = str(doc.get("url", "")).lower()
    doc_title = str(doc.get("title", "")).lower()

    # URL match — compare path portion
    if expected_url:
        expected_lower = expected_url.lower()
        # Extract path for flexible matching
        for url_field in (doc_source, doc_url):
            if expected_lower in url_field or url_field in expected_lower:
                return True
            # Compare last path segments
            exp_path = expected_lower.rstrip("/").rsplit("/", 2)[-2:]
            doc_path = url_field.rstrip("/").rsplit("/", 2)[-2:]
            if exp_path == doc_path and exp_path != [""]:
                return True

    # Title match — substring
    if expected_title:
        expected_title_lower = expected_title.lower()
        # Use first 40 chars as key phrase (titles may be truncated)
        key = expected_title_lower[:40]
        if key in doc_title:
            return True

    return False


def main():
    parser = argparse.ArgumentParser(description="Evaluate synthetic questions (recall)")
    parser.add_argument("--kind", help="Filter by content_kind (e.g. web_page, study_program)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    args = parser.parse_args()

    if not os.path.exists(SYNTHETIC_FILE):
        print(f"ERROR: {SYNTHETIC_FILE} not found. Run generate_synthetic.py first.")
        sys.exit(1)

    with open(SYNTHETIC_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if args.kind:
        questions = [q for q in questions if q["content_kind"] == args.kind]
        if not questions:
            print(f"No questions with content_kind='{args.kind}'")
            sys.exit(1)

    print(f"Evaluating {len(questions)} synthetic questions...\n")

    # Stats per content_kind
    stats: dict[str, dict] = {}
    all_failures = []

    for i, entry in enumerate(questions):
        question = entry["question"]
        expected_url = entry.get("source_url", "")
        expected_title = entry.get("source_title", "")
        content_kind = entry.get("content_kind", "unknown")

        if content_kind not in stats:
            stats[content_kind] = {"pass": 0, "fail": 0, "total_time": 0.0}

        t0 = time.time()
        docs = search_documents(question)
        elapsed = time.time() - t0

        stats[content_kind]["total_time"] += elapsed

        # Check if source appears anywhere in results
        found = any(_source_matches(doc, expected_url, expected_title) for doc in docs)

        if found:
            stats[content_kind]["pass"] += 1
            if args.verbose:
                print(f"  [{i+1}] PASS ({elapsed:.1f}s) {question[:60]}")
        else:
            stats[content_kind]["fail"] += 1
            all_failures.append({
                "question": question,
                "content_kind": content_kind,
                "expected_url": expected_url,
                "expected_title": expected_title,
                "top_results": [
                    {"title": d.get("title", "")[:60], "source": d.get("source", "")[:80]}
                    for d in docs[:3]
                ],
            })
            if args.verbose:
                print(f"  [{i+1}] FAIL ({elapsed:.1f}s) {question[:60]}")
                print(f"         Expected: {expected_title[:50]} | {expected_url[:50]}")
                if docs:
                    print(f"         Got:      {docs[0].get('title', '')[:50]}")

    # ── Report ────────────────────────────────────────────────────────────────
    total_pass = sum(s["pass"] for s in stats.values())
    total_fail = sum(s["fail"] for s in stats.values())
    total = total_pass + total_fail

    print(f"\n{'='*70}")
    print("SYNTHETIC EVALUATION — RECALL RESULTS")
    print(f"{'='*70}")

    print(f"\n{'Content Kind':<25} {'Pass':>6} {'Fail':>6} {'Total':>6} {'Recall':>8} {'Avg Time':>9}")
    print("-" * 68)

    for kind in sorted(stats, key=lambda k: -(stats[k]["pass"] + stats[k]["fail"])):
        s = stats[kind]
        t = s["pass"] + s["fail"]
        pct = 100 * s["pass"] / t if t else 0
        avg_t = s["total_time"] / t if t else 0
        print(f"{kind:<25} {s['pass']:>6} {s['fail']:>6} {t:>6} {pct:>7.1f}% {avg_t:>8.1f}s")

    print("-" * 68)
    if total:
        print(f"{'TOTAL':<25} {total_pass:>6} {total_fail:>6} {total:>6} "
              f"{100*total_pass/total:>7.1f}%")

    # ── Failed queries ────────────────────────────────────────────────────────
    if all_failures:
        print(f"\n{'='*70}")
        print(f"FAILED QUERIES ({len(all_failures)} total)")
        print(f"{'='*70}")
        for fail in all_failures[:80]:  # cap output
            print(f"\n  [{fail['content_kind']}] {fail['question'][:70]}")
            print(f"    Expected: {fail['expected_title'][:60]}")
            if fail["top_results"]:
                print(f"    Got #1:   {fail['top_results'][0]['title']}")

        if len(all_failures) > 30:
            print(f"\n  ... and {len(all_failures) - 30} more failures")


if __name__ == "__main__":
    main()
