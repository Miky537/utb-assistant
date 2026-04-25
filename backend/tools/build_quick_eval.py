#!/usr/bin/env python3
"""
Build a curated quick-eval subset (~50-60 queries) from full datasets +
per-query A/B outcomes.

Strategy: focus on queries where heuristic and baseline diverge ("flippers",
high signal under retrieval/scoring changes), plus a small canary slice of
queries that both paths currently pass (regression detector).

Inputs:
- backend/eval/paraphrases.json
- backend/eval/paraphrases_en.json
- backend/eval/synthetic_questions.json
- per_query.json dumped by `compare_variants.py --per-query-out`

Outputs (overwrites):
- backend/eval/quick/paraphrases_cs.json
- backend/eval/quick/paraphrases_en.json
- backend/eval/quick/synthetic.json

Run:
    python -u backend/eval/compare_variants.py \\
            --workers 8 --per-query-out /tmp/per_query.json
    python backend/tools/build_quick_eval.py /tmp/per_query.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(os.path.dirname(HERE), "eval")
QUICK_DIR = os.path.join(EVAL_DIR, "quick")

PARA_CS = os.path.join(EVAL_DIR, "paraphrases.json")
PARA_EN = os.path.join(EVAL_DIR, "paraphrases_en.json")
SYNTH   = os.path.join(EVAL_DIR, "synthetic_questions.json")

# Per-category sample sizes. Tuned so total ≈ 50-60 queries while still
# giving each category enough datapoints to detect a single-percentage
# shift (each query in a 7-query bucket = 14 % movement).
PARA_PER_CAT = {
    "informal":   7,
    "misspelled": 7,
    "rephrased":  7,
    "short":      7,
}
PARA_EN_PER_CAT = {
    "informal":   3,
    "misspelled": 2,  # only 2 in source dataset
    "rephrased":  3,
    "short":      3,
}
SYNTH_PER_KIND = 2


def _load(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"  wrote {path} ({len(obj)} items)")


def _bucket(h_pass: bool, b_pass: bool) -> str:
    if h_pass and not b_pass:
        return "heur_win"
    if b_pass and not h_pass:
        return "heur_loss"
    if h_pass and b_pass:
        return "both_pass"
    return "both_fail"


def _select_para_subset(full_data, per_query_block, per_cat_quota: dict) -> list:
    """Build a paraphrase subset. Returns a list of test_case dicts where
    each `variants` array is filtered to the selected variant queries."""
    h_outcomes = {pq["query"]: pq["passed"]
                  for pq in per_query_block["heuristic"]}
    b_outcomes = {pq["query"]: pq["passed"]
                  for pq in per_query_block["baseline"]}

    # bucket variants per category
    per_cat: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for entry in full_data:
        for variant in entry["variants"]:
            q = variant["query"]
            if q not in h_outcomes or q not in b_outcomes:
                continue  # skip queries not in per_query (shouldn't happen)
            bucket = _bucket(h_outcomes[q], b_outcomes[q])
            per_cat[variant["type"]][bucket].append((entry, variant))

    # selection per category: prefer flippers, fill with canaries
    selected: list[tuple[dict, dict]] = []
    for cat, quota in per_cat_quota.items():
        wins = list(per_cat[cat]["heur_win"])
        losses = list(per_cat[cat]["heur_loss"])
        canaries = list(per_cat[cat]["both_pass"])

        flippers = wins + losses
        chosen: list = []
        # Take up to (quota - 2) flippers (or all if fewer), reserve ≥2 for canaries.
        flipper_budget = max(quota - 2, len(flippers) if len(flippers) <= 2 else quota // 2)
        chosen.extend(flippers[:flipper_budget])
        # Fill remainder from canaries
        canary_budget = quota - len(chosen)
        chosen.extend(canaries[:canary_budget])
        # If still short (e.g. very few canaries), fall back to any remaining flippers.
        if len(chosen) < quota:
            remaining = [p for p in flippers if p not in chosen]
            chosen.extend(remaining[:quota - len(chosen)])
        selected.extend(chosen)
        print(f"  [{cat}] flippers={len(flippers)} canaries={len(canaries)} "
              f"chosen={len(chosen)} (wins={sum(1 for e,v in chosen if v in [vw for ew,vw in wins])} "
              f"losses={sum(1 for e,v in chosen if v in [vl for el,vl in losses])})")

    # Group selected variants back by test_case so the output matches the
    # input shape (the eval framework iterates entry → variants).
    by_test: dict[str, dict] = {}
    for entry, variant in selected:
        key = entry["test_name"]
        if key not in by_test:
            by_test[key] = {
                "test_number": entry["test_number"],
                "test_name": entry["test_name"],
                "original_query": entry["original_query"],
                "variants": [],
                "assertions": entry["assertions"],
            }
        by_test[key]["variants"].append(variant)

    return list(by_test.values())


def _select_synth_subset(full_data, per_query_block, per_kind: int) -> list:
    h_outcomes = {pq["question"]: pq["passed"]
                  for pq in per_query_block["heuristic"]}
    b_outcomes = {pq["question"]: pq["passed"]
                  for pq in per_query_block["baseline"]}

    per_kind_buckets: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for entry in full_data:
        q = entry["question"]
        if q not in h_outcomes or q not in b_outcomes:
            continue
        bucket = _bucket(h_outcomes[q], b_outcomes[q])
        per_kind_buckets[entry.get("content_kind", "unknown")][bucket].append(entry)

    selected: list = []
    for kind, buckets in sorted(per_kind_buckets.items()):
        wins = list(buckets["heur_win"])
        losses = list(buckets["heur_loss"])
        canaries = list(buckets["both_pass"])
        # 1 flipper + 1 canary minimum; pad with whatever else is available.
        chosen: list = []
        if losses:
            chosen.append(losses[0])
        if wins and len(chosen) < per_kind:
            chosen.append(wins[0])
        if canaries and len(chosen) < per_kind:
            chosen.append(canaries[0])
        # Backfill from any non-empty bucket
        leftovers = (wins[1:] + losses[1:] + canaries[1:])
        for entry in leftovers:
            if len(chosen) >= per_kind:
                break
            if entry not in chosen:
                chosen.append(entry)
        selected.extend(chosen)
        print(f"  [{kind:18s}] flippers={len(wins)+len(losses)} canaries={len(canaries)} "
              f"chosen={len(chosen)}")

    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated quick-eval subsets")
    parser.add_argument("per_query_path",
                        help="Path to per_query JSON dumped by compare_variants.py --per-query-out")
    args = parser.parse_args()

    if not os.path.exists(args.per_query_path):
        print(f"❌ {args.per_query_path} not found", file=sys.stderr)
        sys.exit(1)

    pq = _load(args.per_query_path)

    print("CS paraphrases:")
    cs_full = _load(PARA_CS)
    cs_subset = _select_para_subset(cs_full, pq.get("PARAPHRASE [CS]", {}), PARA_PER_CAT)
    n_cs = sum(len(t["variants"]) for t in cs_subset)
    print(f"  → {len(cs_subset)} test cases / {n_cs} variants")

    print("EN paraphrases:")
    en_full = _load(PARA_EN)
    en_subset = _select_para_subset(en_full, pq.get("PARAPHRASE [EN]", {}), PARA_EN_PER_CAT)
    n_en = sum(len(t["variants"]) for t in en_subset)
    print(f"  → {len(en_subset)} test cases / {n_en} variants")

    print("Synthetic:")
    synth_full = _load(SYNTH)
    synth_subset = _select_synth_subset(synth_full, pq.get("SYNTHETIC", {}), SYNTH_PER_KIND)
    print(f"  → {len(synth_subset)} questions")

    print()
    print("Writing quick subsets:")
    _save(os.path.join(QUICK_DIR, "paraphrases_cs.json"), cs_subset)
    _save(os.path.join(QUICK_DIR, "paraphrases_en.json"), en_subset)
    _save(os.path.join(QUICK_DIR, "synthetic.json"), synth_subset)

    total = n_cs + n_en + len(synth_subset)
    print(f"\nTotal queries: CS {n_cs} + EN {n_en} + synth {len(synth_subset)} = {total}")


if __name__ == "__main__":
    main()
