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
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

EVAL_DIR = os.path.dirname(__file__)
PARAPHRASES_FILE = os.path.join(EVAL_DIR, "paraphrases.json")
SYNTHETIC_FILE = os.path.join(EVAL_DIR, "synthetic_questions.json")
FAITHFULNESS_FILE = os.path.join(EVAL_DIR, "faithfulness_results.json")
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(EVAL_DIR)), "test_logs")


# ---------------------------------------------------------------------------
# 1. Paraphrase evaluation
# ---------------------------------------------------------------------------

def run_paraphrase_eval(verbose: bool = False, search_fn=None,
                        paraphrases_path: str | None = None,
                        max_workers: int = 1) -> dict:
    """Run paraphrase robustness eval. Returns summary dict.

    `paraphrases_path` lets callers run the same checker against alternate
    paraphrase files (e.g. paraphrases_en.json); default is the CS file.

    `max_workers` > 1 fans out the search calls through a ThreadPoolExecutor.
    GPU-bound CE rerank still serialises internally, but the BGE-M3 API +
    Ollama expand + Qdrant + sparse BM25 phases parallelise — typical
    speedup 2-4× on the heuristic path. Scoring + stats aggregation are
    serial; results dict shape is unchanged from the serial run.
    """
    if search_fn is None:
        from backend.search import search_documents
        search_fn = search_documents
    from backend.eval.run_paraphrase_eval import check_retrieval

    path = paraphrases_path or PARAPHRASES_FILE
    if not os.path.exists(path):
        return {"error": f"{path} not found"}

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = {}
    for vtype in ["informal", "misspelled", "short", "rephrased"]:
        stats[vtype] = {"pass": 0, "fail": 0}

    failures = []
    per_query: list[dict] = []

    # Flatten (entry, variant) pairs once so we can dispatch them through
    # the pool by index and re-associate on completion.
    tasks: list[tuple[dict, dict]] = [
        (entry, variant) for entry in data for variant in entry["variants"]
    ]
    total_expected = len(tasks)
    docs_results: list = [None] * total_expected
    timings: list[float] = [0.0] * total_expected
    phase_start = time.time()

    def _search_one(idx: int) -> int:
        _, variant = tasks[idx]
        t0 = time.time()
        docs_results[idx] = search_fn(variant["query"])
        timings[idx] = time.time() - t0
        return idx

    progress_lock = threading.Lock()
    completed = 0

    def _bump_progress() -> None:
        nonlocal completed
        with progress_lock:
            completed += 1
            done = completed
        if not verbose and done % 20 == 0:
            total_search_time = sum(timings[:done] if done == total_expected else timings)
            elapsed = time.time() - phase_start
            avg_ms = 1000 * total_search_time / done
            eta_s = (elapsed / done) * (total_expected - done) if done else 0
            print(
                f"    [{done}/{total_expected}] {100*done/total_expected:.0f}% done, "
                f"elapsed {elapsed:.0f}s, avg {avg_ms:.0f}ms/q (wall+pool), "
                f"ETA {eta_s:.0f}s",
                flush=True,
            )

    workers = max(1, max_workers)
    if workers == 1:
        for i in range(total_expected):
            _search_one(i)
            _bump_progress()
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_search_one, i) for i in range(total_expected)]
            for fut in as_completed(futures):
                fut.result()  # surface exceptions
                _bump_progress()

    # Score serially after all retrievals done.
    total_search_time = sum(timings)
    slowest = (0.0, "")
    total_passed = 0
    for idx, (entry, variant) in enumerate(tasks):
        vtype = variant["type"]
        vquery = variant["query"]
        docs = docs_results[idx]
        el = timings[idx]
        if el > slowest[0]:
            slowest = (el, vquery[:60])
        passed, reasons = check_retrieval(entry["assertions"], docs)
        per_query.append({
            "test": entry["test_name"],
            "type": vtype,
            "query": vquery,
            "passed": passed,
        })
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

    phase_elapsed = time.time() - phase_start
    avg_ms = 1000 * total_search_time / total_expected if total_expected else 0
    print(
        f"    [para timing] {phase_elapsed:.0f}s wall, sum-search {total_search_time:.0f}s "
        f"({workers}w), avg {avg_ms:.0f}ms/q, slowest {slowest[0]*1000:.0f}ms "
        f"({slowest[1]!r})",
        flush=True,
    )
    return {
        "total": total_expected,
        "passed": total_passed,
        "failed": total_expected - total_passed,
        "pct": 100 * total_passed / total_expected if total_expected else 0,
        "by_type": stats,
        "failures": failures,
        "per_query": per_query,
    }


# ---------------------------------------------------------------------------
# 2. Synthetic recall evaluation
# ---------------------------------------------------------------------------

def run_synthetic_eval(verbose: bool = False, search_fn=None,
                        synthetic_path: str | None = None,
                        max_workers: int = 1) -> dict:
    """Run synthetic recall eval. Returns summary dict.

    `synthetic_path` allows pointing at an alternate question file (e.g.
    a quick-eval subset). `max_workers > 1` parallelises retrievals via a
    ThreadPoolExecutor (same caveats as `run_paraphrase_eval`)."""
    if search_fn is None:
        from backend.search import search_documents
        search_fn = search_documents
    from backend.eval.run_synthetic_eval import _source_matches

    path = synthetic_path or SYNTHETIC_FILE
    if not os.path.exists(path):
        return {"error": f"{path} not found"}

    with open(path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    stats = {}
    failures = []
    per_query: list[dict] = []
    n_questions = len(questions)
    docs_results: list = [None] * n_questions
    timings: list[float] = [0.0] * n_questions
    phase_start = time.time()

    def _search_one(idx: int) -> int:
        question = questions[idx]["question"]
        t0 = time.time()
        docs_results[idx] = search_fn(question)
        timings[idx] = time.time() - t0
        return idx

    progress_lock = threading.Lock()
    completed = 0

    def _bump_progress() -> None:
        nonlocal completed
        with progress_lock:
            completed += 1
            done = completed
        if not verbose and done % 30 == 0:
            elapsed = time.time() - phase_start
            avg_ms = 1000 * sum(timings) / done
            eta_s = (elapsed / done) * (n_questions - done) if done else 0
            print(
                f"    [{done}/{n_questions}] {100*done/n_questions:.0f}% done, "
                f"elapsed {elapsed:.0f}s, avg {avg_ms:.0f}ms/q (wall+pool), "
                f"ETA {eta_s:.0f}s",
                flush=True,
            )

    workers = max(1, max_workers)
    if workers == 1:
        for i in range(n_questions):
            _search_one(i)
            _bump_progress()
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_search_one, i) for i in range(n_questions)]
            for fut in as_completed(futures):
                fut.result()
                _bump_progress()

    total_search_time = sum(timings)
    slowest = (0.0, "")
    total_pass = 0
    total_fail = 0
    for i, entry in enumerate(questions):
        question = entry["question"]
        expected_url = entry.get("source_url", "")
        expected_title = entry.get("source_title", "")
        content_kind = entry.get("content_kind", "unknown")
        if content_kind not in stats:
            stats[content_kind] = {"pass": 0, "fail": 0}
        if timings[i] > slowest[0]:
            slowest = (timings[i], question[:60])
        docs = docs_results[i]
        found = any(_source_matches(doc, expected_url, expected_title) for doc in docs)
        per_query.append({
            "question": question,
            "content_kind": content_kind,
            "passed": found,
        })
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

    phase_elapsed = time.time() - phase_start
    avg_ms = 1000 * total_search_time / n_questions if n_questions else 0
    print(
        f"    [synth timing] {phase_elapsed:.0f}s wall, sum-search {total_search_time:.0f}s "
        f"({workers}w), avg {avg_ms:.0f}ms/q, slowest {slowest[0]*1000:.0f}ms "
        f"({slowest[1]!r})",
        flush=True,
    )
    total = total_pass + total_fail
    return {
        "total": total,
        "passed": total_pass,
        "failed": total_fail,
        "pct": 100 * total_pass / total if total else 0,
        "by_kind": stats,
        "failures": failures,
        "per_query": per_query,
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

def print_comparison_report(heuristic: dict, baseline: dict, label: str) -> str:
    """Print side-by-side comparison of heuristic vs baseline. Returns report string."""
    lines = []

    def p(text=""):
        lines.append(text)
        print(text)

    p(f"\n{'='*70}")
    p(f"COMPARISON: {label}  {time.strftime('%d-%m-%Y %H:%M:%S')}")
    p(f"{'='*70}")

    h_pct = heuristic.get("pct", 0)
    b_pct = baseline.get("pct", 0)
    delta = b_pct - h_pct
    # Heuristic dependency: what fraction of remaining gap to 100% do heuristics close?
    dep = (h_pct - b_pct) / (100 - b_pct) * 100 if b_pct < 100 else 0

    p(f"\n{'Metric':<20} {'Heuristic':>12} {'Baseline':>12} {'Delta':>10}")
    p("-" * 58)
    p(f"{'Overall':<20} {h_pct:>11.1f}% {b_pct:>11.1f}% {delta:>+9.1f}%")
    p(f"{'Pass count':<20} {heuristic.get('passed',0):>12} {baseline.get('passed',0):>12}")
    p(f"{'Total':<20} {heuristic.get('total',0):>12} {baseline.get('total',0):>12}")
    p("-" * 58)
    p(f"Heuristic dependency: {dep:.1f}%")

    # Per-type/kind breakdown
    h_breakdown = heuristic.get("by_type") or heuristic.get("by_kind") or {}
    b_breakdown = baseline.get("by_type") or baseline.get("by_kind") or {}
    all_keys = sorted(set(list(h_breakdown.keys()) + list(b_breakdown.keys())))

    if all_keys:
        p(f"\n{'Category':<25} {'Heur%':>8} {'Base%':>8} {'Delta':>8}")
        p("-" * 52)
        for key in all_keys:
            hs = h_breakdown.get(key, {})
            bs = b_breakdown.get(key, {})
            h_total = hs.get("pass", 0) + hs.get("fail", 0)
            b_total = bs.get("pass", 0) + bs.get("fail", 0)
            h_p = 100 * hs.get("pass", 0) / h_total if h_total else 0
            b_p = 100 * bs.get("pass", 0) / b_total if b_total else 0
            d = b_p - h_p
            p(f"{key:<25} {h_p:>7.1f}% {b_p:>7.1f}% {d:>+7.1f}%")

    # Baseline-only failures (queries that heuristic path passes but baseline fails)
    h_fail_set = {f.get("query", f.get("question", "")) for f in heuristic.get("failures", [])}
    b_fail_set = {f.get("query", f.get("question", "")) for f in baseline.get("failures", [])}
    baseline_only_fails = b_fail_set - h_fail_set
    if baseline_only_fails:
        p(f"\n--- Baseline-only failures (sample, max 15) ---")
        for q in sorted(baseline_only_fails)[:15]:
            p(f"  {q}")

    p(f"\n{'='*70}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Unified evaluation runner")
    parser.add_argument("--only", choices=["para", "synth", "faith"],
                        help="Run only one eval type")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    parser.add_argument("--log", action="store_true", help="Write report to test_logs/")
    parser.add_argument("--baseline", action="store_true",
                        help="Run both heuristic and baseline paths, show comparison")
    args = parser.parse_args()

    run_para = args.only in (None, "para")
    run_synth = args.only in (None, "synth")
    run_faith = args.only in (None, "faith")

    # Load models only if running retrieval evals
    if run_para or run_synth:
        print("Loading models and DB...", flush=True)
        import warnings
        warnings.filterwarnings("ignore")
        from backend.config import embedding_model
        from backend import search as _search_module
        _search_module.VERBOSE = False

    para_results = None
    synth_results = None
    faith_results = None

    if run_para:
        print("\n[1/3] Running paraphrase evaluation...", flush=True)
        t0 = time.time()
        para_results = run_paraphrase_eval(verbose=args.verbose)
        print(f"  Done in {time.time()-t0:.0f}s", flush=True)

    if run_synth:
        print("\n[2/3] Running synthetic recall evaluation...", flush=True)
        t0 = time.time()
        synth_results = run_synthetic_eval(verbose=args.verbose)
        print(f"  Done in {time.time()-t0:.0f}s", flush=True)

    if run_faith:
        print("\n[3/3] Loading faithfulness results...", flush=True)
        faith_results = load_faithfulness_results()
        if "error" in faith_results:
            print(f"  {faith_results['error']}")
        else:
            print(f"  Loaded {faith_results['total']} results from {FAITHFULNESS_FILE}")

    report = print_report(para_results, synth_results, faith_results, verbose=args.verbose)

    # ── Baseline comparison ───────────────────────────────────────────────
    baseline_report = ""
    if args.baseline:
        from backend.search import search_documents_baseline

        baseline_para = None
        baseline_synth = None

        if run_para:
            print("\n[baseline] Running paraphrase evaluation...", flush=True)
            t0 = time.time()
            baseline_para = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_baseline)
            print(f"  Done in {time.time()-t0:.0f}s", flush=True)

        if run_synth:
            print("\n[baseline] Running synthetic recall evaluation...", flush=True)
            t0 = time.time()
            baseline_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents_baseline)
            print(f"  Done in {time.time()-t0:.0f}s", flush=True)

        if para_results and baseline_para:
            baseline_report += print_comparison_report(para_results, baseline_para, "PARAPHRASE")
        if synth_results and baseline_synth:
            baseline_report += "\n" + print_comparison_report(synth_results, baseline_synth, "SYNTHETIC RECALL")

    if args.log:
        os.makedirs(LOG_DIR, exist_ok=True)
        ts = time.strftime("%d-%m-%Y-%H-%M-%S")
        log_path = os.path.join(LOG_DIR, f"full_eval_{ts}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(report)
            if baseline_report:
                f.write("\n\n" + baseline_report)
        print(f"\nLog saved to {log_path}")


if __name__ == "__main__":
    main()
