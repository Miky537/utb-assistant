#!/usr/bin/env python3
"""
Evaluate paraphrased query variants against the same retrieval assertions
as the original test cases.

Usage:
    python eval/run_paraphrase_eval.py                  # all paraphrases
    python eval/run_paraphrase_eval.py --test 5         # single original test #
    python eval/run_paraphrase_eval.py --type informal  # single variant type
    python eval/run_paraphrase_eval.py --verbose        # show per-query details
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

PARAPHRASES_FILE = os.path.join(os.path.dirname(__file__), "paraphrases.json")


# ── Assertion checking (mirrors test_retrieval._check_retrieval) ─────────────

def _matches(doc: dict, field: str, substr: str) -> bool:
    return substr.lower() in str(doc.get(field, "")).lower()


def _primary_programme(doc: dict) -> str:
    title = doc.get("title", "")
    for prefix in ("Studijní program:", "Studijni program:", "Study Programme:", "Study Program:"):
        if prefix in title:
            return title.split(prefix, 1)[1].split("|")[0].strip().lower()
    return ""


def check_retrieval(assertions: dict, docs: list[dict]) -> tuple[bool, list[str]]:
    """Check retrieval assertions against returned docs. Returns (passed, failures)."""
    failures = []

    # primary_must_include
    pmi = assertions.get("primary_must_include", "")
    if pmi:
        if not any(pmi.lower() in _primary_programme(doc) for doc in docs):
            failures.append(f'No result has primary programme containing "{pmi}"')

    # source_must_include — all conditions must match on at least one doc
    conditions = assertions.get("source_must_include", [])
    if conditions:
        found = any(
            all(_matches(doc, field, substr) for field, substr in conditions)
            for doc in docs
        )
        if not found:
            cond_str = " AND ".join(f'{f}~"{s}"' for f, s in conditions)
            failures.append(f"No result matched [{cond_str}]")

    # source_any_of — at least one alternative group must match
    any_of = assertions.get("source_any_of", [])
    if any_of:
        found = any(
            any(all(_matches(doc, field, substr) for field, substr in group) for doc in docs)
            for group in any_of
        )
        if not found:
            alt_str = " OR ".join(
                "(" + " AND ".join(f'{f}~"{s}"' for f, s in group) + ")"
                for group in any_of
            )
            failures.append(f"No result matched any of [{alt_str}]")

    # top_doc_must_include
    top_conditions = assertions.get("top_doc_must_include", [])
    if top_conditions and docs:
        if not all(_matches(docs[0], field, substr) for field, substr in top_conditions):
            cond_str = " AND ".join(f'{f}~"{s}"' for f, s in top_conditions)
            failures.append(f"First result did not match [{cond_str}]")

    # source_must_not_dominate
    dom = assertions.get("source_must_not_dominate")
    if dom and docs:
        field, substr = dom
        bad_count = sum(1 for d in docs if _matches(d, field, substr))
        ratio = bad_count / len(docs) if docs else 0
        if ratio > 0.4:
            failures.append(f'Domination: {field}~"{substr}" = {bad_count}/{len(docs)} ({ratio:.0%})')

    return len(failures) == 0, failures


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate paraphrase variants")
    parser.add_argument("--test", "-t", type=int, help="Run only for original test number")
    parser.add_argument("--type", choices=["informal", "misspelled", "short", "rephrased"],
                        help="Run only one variant type")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    args = parser.parse_args()

    if not os.path.exists(PARAPHRASES_FILE):
        print(f"ERROR: {PARAPHRASES_FILE} not found. Run generate_paraphrases.py first.")
        sys.exit(1)

    with open(PARAPHRASES_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.test:
        data = [entry for entry in data if entry["test_number"] == args.test]
        if not data:
            print(f"No paraphrases found for test #{args.test}")
            sys.exit(1)

    # Stats per variant type
    stats: dict[str, dict] = {}
    for vtype in ["informal", "misspelled", "short", "rephrased"]:
        stats[vtype] = {"pass": 0, "fail": 0, "total_time": 0.0, "failures": []}

    total_variants = 0
    total_passed = 0

    for entry in data:
        test_num = entry["test_number"]
        test_name = entry["test_name"]
        assertions = entry["assertions"]
        original_query = entry["original_query"]

        if args.verbose:
            print(f"\n{'='*70}")
            print(f"[{test_num}] {test_name}")
            print(f"  Original: {original_query}")

        for variant in entry["variants"]:
            vtype = variant["type"]
            vquery = variant["query"]

            if args.type and vtype != args.type:
                continue

            total_variants += 1
            t0 = time.time()
            docs = search_documents(vquery)
            elapsed = time.time() - t0

            passed, failures = check_retrieval(assertions, docs)

            stats[vtype]["total_time"] += elapsed
            if passed:
                stats[vtype]["pass"] += 1
                total_passed += 1
                if args.verbose:
                    print(f"  {vtype:12s}: PASS ({elapsed:.1f}s) — {vquery[:60]}")
            else:
                stats[vtype]["fail"] += 1
                stats[vtype]["failures"].append({
                    "test_num": test_num,
                    "test_name": test_name,
                    "query": vquery,
                    "reasons": failures,
                })
                if args.verbose:
                    print(f"  {vtype:12s}: FAIL ({elapsed:.1f}s) — {vquery[:60]}")
                    for reason in failures:
                        print(f"               {reason}")

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("PARAPHRASE EVALUATION RESULTS")
    print(f"{'='*70}")

    print(f"\n{'Variant Type':<16} {'Pass':>6} {'Fail':>6} {'Total':>6} {'Pass%':>7} {'Avg Time':>9}")
    print("-" * 58)

    for vtype in ["informal", "misspelled", "short", "rephrased"]:
        s = stats[vtype]
        total = s["pass"] + s["fail"]
        if total == 0:
            continue
        pct = 100 * s["pass"] / total
        avg_t = s["total_time"] / total
        print(f"{vtype:<16} {s['pass']:>6} {s['fail']:>6} {total:>6} {pct:>6.1f}% {avg_t:>8.1f}s")

    print("-" * 58)
    if total_variants:
        print(f"{'TOTAL':<16} {total_passed:>6} {total_variants - total_passed:>6} "
              f"{total_variants:>6} {100*total_passed/total_variants:>6.1f}%")

    # ── Failed queries detail ─────────────────────────────────────────────────
    all_failures = []
    for vtype in stats:
        all_failures.extend(stats[vtype]["failures"])

    if all_failures:
        print(f"\n{'='*70}")
        print(f"FAILED QUERIES ({len(all_failures)} total)")
        print(f"{'='*70}")
        for fail in all_failures:
            print(f"\n  [{fail['test_num']}] {fail['test_name']} ({fail.get('query', '')[:60]})")
            for reason in fail["reasons"]:
                print(f"    - {reason}")


if __name__ == "__main__":
    main()
