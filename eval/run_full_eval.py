#!/usr/bin/env python3
"""
Unified evaluation runner — runs all eval types and prints a single report.

  1. Paraphrase robustness  (retrieval-only, ~2 min)
  2. Synthetic recall        (retrieval-only, ~5 min)
  3. Faithfulness            (reads from saved results, or runs live with --live-faithfulness)

Usage:
    python eval/run_full_eval.py              # run paraphrase + synthetic, read faithfulness from file
    python eval/run_full_eval.py --log        # also write report to test_logs/
    python eval/run_full_eval.py --verbose    # show per-query details
    python eval/run_full_eval.py --only para  # only paraphrase
    python eval/run_full_eval.py --only synth # only synthetic
    python eval/run_full_eval.py --only faith # only faithfulness (from file)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EVAL_DIR = os.path.dirname(__file__)
PARAPHRASES_FILE = os.path.join(EVAL_DIR, "paraphrases.json")
SYNTHETIC_FILE = os.path.join(EVAL_DIR, "synthetic_questions.json")
FAITHFULNESS_FILE = os.path.join(EVAL_DIR, "faithfulness_results.json")
LOG_DIR = os.path.join(os.path.dirname(EVAL_DIR), "test_logs")


# ---------------------------------------------------------------------------
# 1. Paraphrase evaluation
# ---------------------------------------------------------------------------

def run_paraphrase_eval(verbose: bool = False) -> dict:
    """Run paraphrase robustness eval. Returns summary dict."""
    from search import search_documents
    from eval.run_paraphrase_eval import check_retrieval

    if not os.path.exists(PARAPHRASES_FILE):
        return {"error": f"{PARAPHRASES_FILE} not found"}

    with open(PARAPHRASES_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = {}
    for vtype in ["informal", "misspelled", "short", "rephrased"]:
        stats[vtype] = {"pass": 0, "fail": 0}

    total_variants = 0
    total_passed = 0
    failures = []

    for entry in data:
        assertions = entry["assertions"]
        for variant in entry["variants"]:
            vtype = variant["type"]
            vquery = variant["query"]
            total_variants += 1

            docs = search_documents(vquery)
            passed, reasons = check_retrieval(assertions, docs)

            if passed:
                stats[vtype]["pass"] += 1
                total_passed += 1
            else:
                stats[vtype]["fail"] += 1
                failures.append({
                    "test": entry["test_name"],
                    "type": vtype,
                    "query": vquery[:60],
                    "reasons": reasons,
                })

            if verbose:
                mark = "PASS" if passed else "FAIL"
                print(f"    [{mark}] {vtype:12s} {vquery[:55]}")

    return {
        "total": total_variants,
        "passed": total_passed,
        "failed": total_variants - total_passed,
        "pct": 100 * total_passed / total_variants if total_variants else 0,
        "by_type": stats,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 2. Synthetic recall evaluation
# ---------------------------------------------------------------------------

def run_synthetic_eval(verbose: bool = False) -> dict:
    """Run synthetic recall eval. Returns summary dict."""
    from search import search_documents
    from eval.run_synthetic_eval import _source_matches

    if not os.path.exists(SYNTHETIC_FILE):
        return {"error": f"{SYNTHETIC_FILE} not found"}

    with open(SYNTHETIC_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    stats = {}
    total_pass = 0
    total_fail = 0
    failures = []

    for i, entry in enumerate(questions):
        question = entry["question"]
        expected_url = entry.get("source_url", "")
        expected_title = entry.get("source_title", "")
        content_kind = entry.get("content_kind", "unknown")

        if content_kind not in stats:
            stats[content_kind] = {"pass": 0, "fail": 0}

        docs = search_documents(question)
        found = any(_source_matches(doc, expected_url, expected_title) for doc in docs)

        if found:
            stats[content_kind]["pass"] += 1
            total_pass += 1
        else:
            stats[content_kind]["fail"] += 1
            total_fail += 1
            failures.append({
                "question": question[:60],
                "content_kind": content_kind,
                "expected": expected_title[:50],
            })

        if verbose and not found:
            print(f"    [FAIL] [{content_kind}] {question[:55]}")
        elif verbose and (i + 1) % 50 == 0:
            print(f"    ... {i+1}/{len(questions)}")

    total = total_pass + total_fail
    return {
        "total": total,
        "passed": total_pass,
        "failed": total_fail,
        "pct": 100 * total_pass / total if total else 0,
        "by_kind": stats,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 3. Faithfulness (from saved results)
# ---------------------------------------------------------------------------

def load_faithfulness_results() -> dict:
    """Load faithfulness results from JSON file."""
    if not os.path.exists(FAITHFULNESS_FILE):
        return {"error": f"{FAITHFULNESS_FILE} not found — run run_faithfulness_eval.py first"}

    with open(FAITHFULNESS_FILE, "r", encoding="utf-8") as f:
        results = json.load(f)

    stats = {"faithful": 0, "partial": 0, "unfaithful": 0, "error": 0, "unknown": 0}
    kind_stats = {}
    failures = []

    for r in results:
        verdict = r["verdict"]
        kind = r.get("content_kind", "unknown")

        if kind not in kind_stats:
            kind_stats[kind] = {"faithful": 0, "partial": 0, "unfaithful": 0, "other": 0, "total": 0}
        kind_stats[kind]["total"] += 1

        if verdict in stats:
            stats[verdict] += 1
        else:
            stats["unknown"] += 1

        bucket = verdict if verdict in ("faithful", "partial", "unfaithful") else "other"
        kind_stats[kind][bucket] += 1

        if verdict in ("unfaithful", "partial"):
            failures.append({
                "question": r["question"][:60],
                "verdict": verdict,
                "reason": r.get("reason", "")[:100],
                "content_kind": kind,
            })

    total = stats["faithful"] + stats["partial"] + stats["unfaithful"]
    return {
        "total": total,
        "faithful": stats["faithful"],
        "partial": stats["partial"],
        "unfaithful": stats["unfaithful"],
        "faithful_pct": 100 * stats["faithful"] / total if total else 0,
        "by_kind": kind_stats,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Combined report
# ---------------------------------------------------------------------------

def print_report(para: dict | None, synth: dict | None, faith: dict | None,
                 verbose: bool = False) -> str:
    """Print combined report. Returns the report as a string."""
    lines = []

    def p(text=""):
        lines.append(text)
        print(text)

    p(f"\n{'='*70}")
    p(f"FULL EVALUATION REPORT  {time.strftime('%d-%m-%Y %H:%M:%S')}")
    p(f"{'='*70}")

    # ── Summary table ─────────────────────────────────────────────────────
    p(f"\n{'Metric':<30} {'Result':>10} {'Detail':>20}")
    p("-" * 65)

    if para and "error" not in para:
        p(f"{'Paraphrase robustness':<30} {para['pct']:>9.1f}% {para['passed']}/{para['total']} pass")
    elif para:
        p(f"{'Paraphrase robustness':<30} {'ERROR':>10} {para['error'][:20]}")

    if synth and "error" not in synth:
        p(f"{'Synthetic recall':<30} {synth['pct']:>9.1f}% {synth['passed']}/{synth['total']} pass")
    elif synth:
        p(f"{'Synthetic recall':<30} {'ERROR':>10} {synth['error'][:20]}")

    if faith and "error" not in faith:
        p(f"{'Faithfulness':<30} {faith['faithful_pct']:>9.1f}% {faith['faithful']}/{faith['total']} faithful")
        if faith["partial"]:
            p(f"{'  (partial)':<30} {'':>10} {faith['partial']} partial")
        if faith["unfaithful"]:
            p(f"{'  (unfaithful)':<30} {'':>10} {faith['unfaithful']} unfaithful")
    elif faith:
        p(f"{'Faithfulness':<30} {'ERROR':>10} {faith['error'][:20]}")

    p("-" * 65)

    # ── Paraphrase detail ─────────────────────────────────────────────────
    if para and "error" not in para and para.get("by_type"):
        p(f"\n--- Paraphrase by variant type ---")
        p(f"{'Type':<16} {'Pass':>6} {'Fail':>6} {'Pass%':>7}")
        p("-" * 38)
        for vtype in ["informal", "misspelled", "short", "rephrased"]:
            s = para["by_type"].get(vtype, {})
            t = s.get("pass", 0) + s.get("fail", 0)
            if t == 0:
                continue
            pct = 100 * s["pass"] / t
            p(f"{vtype:<16} {s['pass']:>6} {s['fail']:>6} {pct:>6.1f}%")

    # ── Synthetic detail ──────────────────────────────────────────────────
    if synth and "error" not in synth and synth.get("by_kind"):
        p(f"\n--- Synthetic recall by content kind ---")
        p(f"{'Content Kind':<25} {'Pass':>6} {'Fail':>6} {'Recall':>8}")
        p("-" * 50)
        for kind in sorted(synth["by_kind"], key=lambda k: -(synth["by_kind"][k]["pass"] + synth["by_kind"][k]["fail"])):
            s = synth["by_kind"][kind]
            t = s["pass"] + s["fail"]
            pct = 100 * s["pass"] / t if t else 0
            p(f"{kind:<25} {s['pass']:>6} {s['fail']:>6} {pct:>7.1f}%")

    # ── Faithfulness detail ───────────────────────────────────────────────
    if faith and "error" not in faith and faith.get("by_kind"):
        p(f"\n--- Faithfulness by content kind ---")
        p(f"{'Content Kind':<25} {'Faith':>6} {'Part':>6} {'Unfth':>6} {'Total':>6} {'Faith%':>8}")
        p("-" * 65)
        for kind in sorted(faith["by_kind"], key=lambda k: -faith["by_kind"][k]["total"]):
            s = faith["by_kind"][kind]
            f_pct = 100 * s["faithful"] / s["total"] if s["total"] else 0
            p(f"{kind:<25} {s['faithful']:>6} {s['partial']:>6} {s['unfaithful']:>6} {s['total']:>6} {f_pct:>7.1f}%")

    # ── Failures summary ──────────────────────────────────────────────────
    all_failures = []
    if para and "error" not in para:
        all_failures += [(f"[para] {f['type']:12s} {f['query']}", f['reasons'][0] if f['reasons'] else "") for f in para.get("failures", [])[:10]]
    if synth and "error" not in synth:
        all_failures += [(f"[synth] [{f['content_kind']}] {f['question']}", f"expected: {f['expected']}") for f in synth.get("failures", [])[:10]]
    if faith and "error" not in faith:
        all_failures += [(f"[faith] [{f['content_kind']}] {f['question']}", f"{f['verdict']}: {f['reason']}") for f in faith.get("failures", [])[:10]]

    if all_failures:
        p(f"\n--- Sample failures (max 10 per type) ---")
        for desc, detail in all_failures:
            p(f"  {desc}")
            if detail:
                p(f"    {detail[:100]}")

    p(f"\n{'='*70}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Unified evaluation runner")
    parser.add_argument("--only", choices=["para", "synth", "faith"],
                        help="Run only one eval type")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    parser.add_argument("--log", action="store_true", help="Write report to test_logs/")
    args = parser.parse_args()

    run_para = args.only in (None, "para")
    run_synth = args.only in (None, "synth")
    run_faith = args.only in (None, "faith")

    # Load models only if running retrieval evals
    if run_para or run_synth:
        print("Loading models and DB...")
        import warnings
        warnings.filterwarnings("ignore")
        from config import embedding_model
        import search as _search_module
        _search_module.VERBOSE = False

    para_results = None
    synth_results = None
    faith_results = None

    if run_para:
        print("\n[1/3] Running paraphrase evaluation...")
        t0 = time.time()
        para_results = run_paraphrase_eval(verbose=args.verbose)
        print(f"  Done in {time.time()-t0:.0f}s")

    if run_synth:
        print("\n[2/3] Running synthetic recall evaluation...")
        t0 = time.time()
        synth_results = run_synthetic_eval(verbose=args.verbose)
        print(f"  Done in {time.time()-t0:.0f}s")

    if run_faith:
        print("\n[3/3] Loading faithfulness results...")
        faith_results = load_faithfulness_results()
        if "error" in faith_results:
            print(f"  {faith_results['error']}")
        else:
            print(f"  Loaded {faith_results['total']} results from {FAITHFULNESS_FILE}")

    report = print_report(para_results, synth_results, faith_results, verbose=args.verbose)

    if args.log:
        os.makedirs(LOG_DIR, exist_ok=True)
        ts = time.strftime("%d-%m-%Y-%H-%M-%S")
        log_path = os.path.join(LOG_DIR, f"full_eval_{ts}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n📄 Log saved to {log_path}")


if __name__ == "__main__":
    main()
