#!/usr/bin/env python3
"""
Eval reporter for the production retrieval path, with an optional A/B against
an alternative RERANK_TOP_N value.

Usage:
    python eval/compare_variants.py                       # single-path eval
    python eval/compare_variants.py --rerank-top-n 20     # A/B prod (80) vs N=20
    python eval/compare_variants.py --only para           # paraphrase only (faster)
    python eval/compare_variants.py --only synth          # synthetic only
    python eval/compare_variants.py --verbose             # per-query details
    python eval/compare_variants.py --log                 # save to test_logs/

Sprint 16: the prior heuristic vs baseline A/B was retired after the
heuristic path itself was deleted (see EVAL_RESULTS.md Sprint 15 row).
The remaining A/B handle on the production path is `RERANK_TOP_N` — Sprint
15 moved it from 20 to 80, and this script now lets us sweep that or any
future single-knob change without rebuilding the harness.
"""
import argparse
import os
import sys
import time

# Line-buffered stdout so progress shows in real time when piped to a log.
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "test_logs")


def main():
    parser = argparse.ArgumentParser(description="Production retrieval eval with optional RERANK_TOP_N A/B")
    parser.add_argument("--only", choices=["para", "para-cs", "para-en", "synth"],
                        help="Run only one eval type. 'para' = both CS+EN; 'para-cs'/'para-en' = single language")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    parser.add_argument("--log", action="store_true", help="Write report to test_logs/")
    parser.add_argument("--rerank-top-n", type=int, default=None,
                        help="If set, also run a B-path with RERANK_TOP_N=N and compare against production.")
    parser.add_argument(
        "--quick", action="store_true",
        help="Use curated quick-eval subsets from backend/eval/quick/ (~3-5 min).",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Concurrent search calls. Set 1 for serial run with deterministic timings.",
    )
    parser.add_argument(
        "--per-query-out", default="",
        help="Optional path: dump per-query pass/fail JSON. Used by tools/build_quick_eval.py.",
    )
    args = parser.parse_args()

    run_para_cs = args.only in (None, "para", "para-cs")
    run_para_en = args.only in (None, "para", "para-en")
    run_para = run_para_cs or run_para_en
    run_synth = args.only in (None, "synth")

    print("Loading models and DB...", flush=True)
    import warnings
    warnings.filterwarnings("ignore")
    from backend.config import embedding_model  # noqa: F401 — triggers model load
    from backend import search as _search_module
    _search_module.VERBOSE = False

    from backend.search import search_documents
    from backend.eval.run_full_eval import run_paraphrase_eval, run_synthetic_eval, print_comparison_report

    prod_fn = search_documents
    prod_label = "production"

    ab_enabled = args.rerank_top_n is not None
    if ab_enabled:
        ab_n = args.rerank_top_n
        ab_fn = lambda q, n_results=15: search_documents(q, n_results=n_results, rerank_top_n=ab_n)
        ab_label = f"rerank_top_n={ab_n}"
    else:
        ab_fn = None
        ab_label = None

    full_report = ""

    EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
    QUICK_DIR = os.path.join(EVAL_DIR, "quick")
    EN_PARAPHRASES_FILE = os.path.join(EVAL_DIR, "paraphrases_en.json")
    QUICK_CS_FILE = os.path.join(QUICK_DIR, "paraphrases_cs.json")
    QUICK_EN_FILE = os.path.join(QUICK_DIR, "paraphrases_en.json")
    QUICK_SYNTH_FILE = os.path.join(QUICK_DIR, "synthetic.json")

    if args.quick and not os.path.isdir(QUICK_DIR):
        print(f"❌ --quick requires {QUICK_DIR}/. Run tools/build_quick_eval.py first.")
        sys.exit(1)

    cs_para_path = QUICK_CS_FILE if args.quick else None  # None → default CS file
    en_para_path = QUICK_EN_FILE if args.quick else EN_PARAPHRASES_FILE
    synth_path = QUICK_SYNTH_FILE if args.quick else None

    # Per-query buckets, dumped at end if --per-query-out is set.
    per_query_out: dict = {}

    def _stash_per_query(label: str, path_label: str, result: dict) -> None:
        if args.per_query_out and "per_query" in result:
            per_query_out.setdefault(label, {})[path_label] = result["per_query"]

    if run_para:
        def _run_para_block(path_or_none, lang_label):
            label = f"PARAPHRASE [{lang_label}]"
            print(f"\n[{prod_label}] Running paraphrase evaluation [{lang_label}]...")
            t0 = time.time()
            p = run_paraphrase_eval(verbose=args.verbose, search_fn=prod_fn,
                                    paraphrases_path=path_or_none,
                                    max_workers=args.workers)
            _stash_per_query(label, prod_label, p)
            print(f"  Done in {time.time()-t0:.0f}s")
            out = ""
            if not ab_enabled:
                p_pct = p.get("pct", 0)
                # COMPARISON: prefix kept so backend/eval/compare_models.py
                # _parse_compare_output regex matches the single-path output.
                print(f"\nCOMPARISON: {label}: {prod_label}")
                print(f"{'Overall':<20} {p_pct:>11.1f}%")
                out += f"\nCOMPARISON: {label}: {prod_label}\nOverall                    {p_pct:.1f}%\n"
            else:
                print(f"\n[{ab_label}] Running paraphrase evaluation [{lang_label}]...")
                t0 = time.time()
                b = run_paraphrase_eval(verbose=args.verbose, search_fn=ab_fn,
                                        paraphrases_path=path_or_none,
                                        max_workers=args.workers)
                _stash_per_query(label, ab_label, b)
                print(f"  Done in {time.time()-t0:.0f}s")
                out += print_comparison_report(p, b, f"{label}: {prod_label} vs {ab_label}")
            return out

        if run_para_cs:
            full_report += _run_para_block(cs_para_path, "CS")
        if run_para_en:
            full_report += _run_para_block(en_para_path, "EN")

    if run_synth:
        print(f"\n[{prod_label}] Running synthetic recall evaluation...")
        t0 = time.time()
        p_synth = run_synthetic_eval(verbose=args.verbose, search_fn=prod_fn,
                                     synthetic_path=synth_path,
                                     max_workers=args.workers)
        _stash_per_query("SYNTHETIC", prod_label, p_synth)
        print(f"  Done in {time.time()-t0:.0f}s")

        if not ab_enabled:
            p_pct = p_synth.get("pct", 0)
            # COMPARISON: prefix kept so backend/eval/compare_models.py
            # _parse_compare_output regex matches the single-path output.
            print(f"\nCOMPARISON: SYNTHETIC: {prod_label}")
            print(f"{'Overall':<20} {p_pct:>11.1f}%")
            full_report += f"\nCOMPARISON: SYNTHETIC: {prod_label}\nOverall                    {p_pct:.1f}%\n"
        else:
            print(f"\n[{ab_label}] Running synthetic recall evaluation...")
            t0 = time.time()
            b_synth = run_synthetic_eval(verbose=args.verbose, search_fn=ab_fn,
                                         synthetic_path=synth_path,
                                         max_workers=args.workers)
            _stash_per_query("SYNTHETIC", ab_label, b_synth)
            print(f"  Done in {time.time()-t0:.0f}s")

            full_report += "\n" + print_comparison_report(p_synth, b_synth, f"SYNTHETIC: {prod_label} vs {ab_label}")

    if args.per_query_out and per_query_out:
        import json as _json
        with open(args.per_query_out, "w", encoding="utf-8") as _f:
            _json.dump(per_query_out, _f, ensure_ascii=False, indent=2)
        print(f"\nPer-query outcomes saved to {args.per_query_out}")

    if args.log and full_report:
        os.makedirs(LOG_DIR, exist_ok=True)
        ts = time.strftime("%d-%m-%Y-%H-%M-%S")
        if ab_enabled:
            log_path = os.path.join(LOG_DIR, f"compare_rerank_{args.rerank_top_n}_{ts}.log")
        elif run_para_en:
            log_path = os.path.join(LOG_DIR, f"compare_with_en_{ts}.log")
        else:
            log_path = os.path.join(LOG_DIR, f"compare_{ts}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(full_report)
        print(f"\nLog saved to {log_path}")


if __name__ == "__main__":
    main()
