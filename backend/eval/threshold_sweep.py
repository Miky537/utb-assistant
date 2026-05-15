#!/usr/bin/env python3
"""
Sweep MIN_CE_REJECT × MIN_CE_RELEVANCE thresholds against paraphrase + synthetic
datasets. For each combo, report zone counts, accuracy per zone, and refusal rate.

Per-query data (max_ce, time_aware, passed) is cached on first run so sweeps and
ad-hoc analysis are cheap. Pass --rebuild to re-run retrieval.

Usage:
    python -u backend/eval/threshold_sweep.py            # collect (or use cache) + sweep
    python -u backend/eval/threshold_sweep.py --rebuild  # force re-run retrieval
    python -u backend/eval/threshold_sweep.py --diff 0.20:0.15 0.20:0.30   # compare two combos
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

print("Loading models and DB...")
import warnings
warnings.filterwarnings("ignore")
from backend.config import embedding_model  # noqa: F401  (loads BGE)
from backend import search as _search_module
from backend.search import search_documents
_search_module.VERBOSE = False

from backend.eval.run_paraphrase_eval import check_retrieval
from backend.eval.run_synthetic_eval import _source_matches
from backend.rag_chatbot import _should_force_partial_time_aware

PARAPHRASES_FILE = os.path.join(os.path.dirname(__file__), "paraphrases.json")
SYNTHETIC_FILE = os.path.join(os.path.dirname(__file__), "synthetic_questions.json")
DEFAULT_CACHE = os.path.join(os.path.dirname(__file__), "threshold_sweep_cache.json")


# ── Data collection ──────────────────────────────────────────────────────────

def _row_from_docs(docs, query: str, passed: bool, **extra) -> dict:
    max_ce = getattr(docs, "max_ce_score", None)
    top_url = ""
    top_title = ""
    if docs:
        top_url = (docs[0].get("url") or docs[0].get("source") or "")[:120]
        top_title = (docs[0].get("title") or "")[:80]
    return {
        "query": query,
        "max_ce": max_ce,
        "n_docs": len(docs),
        "time_aware": _should_force_partial_time_aware(docs, query),
        "passed": bool(passed),
        "top_url": top_url,
        "top_title": top_title,
        **extra,
    }


def collect(cache_path: str, rebuild: bool) -> dict:
    if not rebuild and os.path.exists(cache_path):
        print(f"Using cached results from {cache_path} (use --rebuild to refresh).")
        with open(cache_path) as f:
            return json.load(f)

    out = {"paraphrases": [], "synthetic": []}

    with open(PARAPHRASES_FILE) as f:
        para = json.load(f)
    n_variants = sum(len(e["variants"]) for e in para)
    print(f"Running {n_variants} paraphrase variants...")
    t0 = time.time()
    for i, entry in enumerate(para, 1):
        for v in entry["variants"]:
            q = v["query"]
            docs = search_documents(q)
            passed, _ = check_retrieval(entry["assertions"], docs)
            out["paraphrases"].append(_row_from_docs(
                docs, q, passed,
                test_number=entry["test_number"],
                test_name=entry["test_name"],
                vtype=v["type"],
            ))
        if i % 5 == 0 or i == len(para):
            print(f"  {i}/{len(para)} entries  ({time.time()-t0:.0f}s)")
    print(f"  paraphrases done in {time.time()-t0:.0f}s")

    with open(SYNTHETIC_FILE) as f:
        synth = json.load(f)
    print(f"Running {len(synth)} synthetic queries...")
    t0 = time.time()
    for i, entry in enumerate(synth, 1):
        q = entry["question"]
        docs = search_documents(q)
        found = any(_source_matches(d, entry.get("source_url", ""),
                                    entry.get("source_title", ""),
                                    entry.get("acceptable_urls", []) or [])
                    for d in docs)
        out["synthetic"].append(_row_from_docs(
            docs, q, found,
            id=entry["id"],
            content_kind=entry.get("content_kind", "unknown"),
        ))
        if i % 25 == 0 or i == len(synth):
            print(f"  {i}/{len(synth)} done  ({time.time()-t0:.0f}s)")
    print(f"  synthetic done in {time.time()-t0:.0f}s")

    with open(cache_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Cached to {cache_path}")
    return out


# ── Zone simulation ──────────────────────────────────────────────────────────

def zone_for(row: dict, min_reject: float, min_relevance: float) -> str:
    """Mirror _classify_for_llm zone selection (skipping 'ambiguous' branch)."""
    n_docs = row["n_docs"]
    max_ce = row["max_ce"]
    if n_docs == 0:
        return "ABSTAIN_SOFT"
    if max_ce is not None and max_ce < min_reject:
        return "ABSTAIN_SOFT"
    low_confidence = max_ce is not None and max_ce < min_relevance
    if low_confidence or row["time_aware"]:
        return "PARTIAL"
    return "ANSWER"


def _zone_stats(rows, min_reject, min_relevance):
    z = {z_: {"n": 0, "pass": 0} for z_ in ("ANSWER", "PARTIAL", "ABSTAIN_SOFT")}
    for r in rows:
        zk = zone_for(r, min_reject, min_relevance)
        z[zk]["n"] += 1
        if r["passed"]:
            z[zk]["pass"] += 1
    return z


# ── Reporting ────────────────────────────────────────────────────────────────

def ce_distribution(rows, name):
    bins = [(0.00, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25),
            (0.25, 0.30), (0.30, 0.35), (0.35, 0.40), (0.40, 0.50),
            (0.50, 0.70), (0.70, 1.50)]
    no_docs = [0, 0]
    counts = {b: [0, 0] for b in bins}
    for r in rows:
        ce = r["max_ce"]
        if ce is None or r["n_docs"] == 0:
            no_docs[0] += 1
            no_docs[1] += int(r["passed"])
            continue
        for lo, hi in bins:
            if lo <= ce < hi:
                counts[(lo, hi)][0] += 1
                counts[(lo, hi)][1] += int(r["passed"])
                break
    print(f"\n{'='*60}")
    print(f"CE DISTRIBUTION — {name} ({len(rows)} queries)")
    print(f"{'='*60}")
    print(f"{'CE range':<14} {'#total':>7} {'#pass':>7} {'pass%':>7}")
    print("-" * 40)
    n_, p_ = no_docs
    pct = (100*p_/n_) if n_ else 0.0
    print(f"{'(no docs)':<14} {n_:>7} {p_:>7} {pct:>6.1f}%")
    for lo, hi in bins:
        n, p = counts[(lo, hi)]
        if n == 0:
            continue
        pct = (100*p/n) if n else 0.0
        print(f"[{lo:.2f},{hi:.2f}){' ':<3} {n:>7} {p:>7} {pct:>6.1f}%")


def sweep_table(rows, name, sweep_reject, sweep_relevance):
    print(f"\n{'='*92}")
    print(f"SWEEP — {name} ({len(rows)} queries)")
    print(f"{'='*92}")
    print(f"{'REJ':>5} {'REL':>5}  "
          f"{'ANS#':>5} {'ANS%pass':>9}  "
          f"{'PART#':>6} {'PART%pass':>10}  "
          f"{'ABS#':>5} {'ABS%pass':>9}  "
          f"{'Refusal':>8} {'OvrPass':>8}")
    print("-" * 92)
    for mr in sweep_reject:
        for mre in sweep_relevance:
            if mre < mr:
                continue
            z = _zone_stats(rows, mr, mre)
            ans, par, ab = z["ANSWER"], z["PARTIAL"], z["ABSTAIN_SOFT"]
            total = len(rows)
            total_pass = ans["pass"] + par["pass"] + ab["pass"]
            ans_pct = (100*ans["pass"]/ans["n"]) if ans["n"] else 0.0
            par_pct = (100*par["pass"]/par["n"]) if par["n"] else 0.0
            ab_pct = (100*ab["pass"]/ab["n"]) if ab["n"] else 0.0
            ref = 100*ab["n"]/total
            ovr = 100*total_pass/total
            print(f"{mr:>5.2f} {mre:>5.2f}  "
                  f"{ans['n']:>5} {ans_pct:>8.1f}%  "
                  f"{par['n']:>6} {par_pct:>9.1f}%  "
                  f"{ab['n']:>5} {ab_pct:>8.1f}%  "
                  f"{ref:>7.1f}% {ovr:>7.1f}%")


def diff_combos(rows, name, combos):
    """Print a per-combo summary side-by-side."""
    print(f"\n{'='*72}")
    print(f"COMBO COMPARISON — {name} ({len(rows)} queries)")
    print(f"{'='*72}")
    header = f"{'combo (REJ:REL)':<16} {'ANS':>5} {'PART':>5} {'ABS':>5} {'Refusal':>8} {'PartPass':>9} {'AbsPass':>8}"
    print(header)
    print("-" * 72)
    for mr, mre in combos:
        z = _zone_stats(rows, mr, mre)
        ans, par, ab = z["ANSWER"], z["PARTIAL"], z["ABSTAIN_SOFT"]
        total = len(rows)
        ref = 100*ab["n"]/total
        par_pct = (100*par["pass"]/par["n"]) if par["n"] else 0.0
        ab_pct = (100*ab["pass"]/ab["n"]) if ab["n"] else 0.0
        print(f"{mr:.2f}:{mre:.2f}{'':<7} {ans['n']:>5} {par['n']:>5} {ab['n']:>5} "
              f"{ref:>7.1f}% {par_pct:>8.1f}% {ab_pct:>7.1f}%")


def list_zone_movers(rows, name, baseline, candidate, max_show=10):
    """Show queries that change zone from baseline to candidate."""
    mr_b, mre_b = baseline
    mr_c, mre_c = candidate

    movers = []
    for r in rows:
        z_b = zone_for(r, mr_b, mre_b)
        z_c = zone_for(r, mr_c, mre_c)
        if z_b != z_c:
            movers.append((z_b, z_c, r))

    print(f"\n{'='*92}")
    print(f"ZONE MOVERS — {name}: {mr_b:.2f}:{mre_b:.2f}  →  {mr_c:.2f}:{mre_c:.2f} "
          f"({len(movers)} queries change zone)")
    print(f"{'='*92}")
    by_transition = defaultdict(list)
    for z_b, z_c, r in movers:
        by_transition[(z_b, z_c)].append(r)
    for (z_b, z_c), items in sorted(by_transition.items()):
        items.sort(key=lambda r: (r["max_ce"] if r["max_ce"] is not None else -1))
        print(f"\n  {z_b}  →  {z_c}   ({len(items)} queries)")
        for r in items[:max_show]:
            ce = f"{r['max_ce']:.3f}" if r["max_ce"] is not None else "  -- "
            ta = "T" if r["time_aware"] else " "
            ok = "✓" if r["passed"] else "✗"
            top = r.get("top_title") or r.get("top_url", "")
            print(f"    ce={ce} ta={ta} pass={ok}  q={r['query'][:55]:<55}  → {top[:45]}")
        if len(items) > max_show:
            print(f"    ... +{len(items)-max_show} more")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_combo(s: str) -> tuple[float, float]:
    a, b = s.split(":")
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--rebuild", action="store_true",
                    help="Re-run retrieval instead of using cache")
    ap.add_argument("--diff", nargs=2, metavar="COMBO",
                    help="Two REJ:REL combos to compare side-by-side and list zone movers")
    args = ap.parse_args()

    data = collect(args.cache, args.rebuild)
    para_rows = data["paraphrases"]
    synth_rows = data["synthetic"]

    ce_distribution(para_rows, "PARAPHRASES")
    ce_distribution(synth_rows, "SYNTHETIC")

    sweep_reject = [0.15, 0.20, 0.25, 0.30]
    sweep_relevance = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    sweep_table(para_rows, "PARAPHRASES", sweep_reject, sweep_relevance)
    sweep_table(synth_rows, "SYNTHETIC", sweep_reject, sweep_relevance)

    if args.diff:
        baseline = parse_combo(args.diff[0])
        candidate = parse_combo(args.diff[1])
        diff_combos(para_rows, "PARAPHRASES", [baseline, candidate])
        diff_combos(synth_rows, "SYNTHETIC", [baseline, candidate])
        list_zone_movers(para_rows, "PARAPHRASES", baseline, candidate)
        list_zone_movers(synth_rows, "SYNTHETIC", baseline, candidate)


if __name__ == "__main__":
    main()
