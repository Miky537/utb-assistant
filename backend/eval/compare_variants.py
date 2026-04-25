#!/usr/bin/env python3
"""
Side-by-side comparison of search path variants.

Usage:
    python eval/compare_variants.py                  # heuristic vs baseline
    python eval/compare_variants.py --rewrite        # + baseline with LLM query rewriting
    python eval/compare_variants.py --only para      # paraphrase only (faster)
    python eval/compare_variants.py --only synth     # synthetic only
    python eval/compare_variants.py --verbose        # per-query details
    python eval/compare_variants.py --log            # save to test_logs/
    python eval/compare_variants.py --disable h6_auth_studyoffice,h13_auth_calendar
                                                     # ablate heuristics: heuristic path
                                                     # runs with these names disabled
"""
import argparse
import os
import sys
import time

# Line-buffered stdout so background runs show progress instead of dumping at the end
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "test_logs")


def main():
    parser = argparse.ArgumentParser(description="A/B comparison: heuristic vs baseline vs rewrite")
    parser.add_argument("--only", choices=["para", "para-cs", "para-en", "synth"],
                        help="Run only one eval type. 'para' = both CS+EN; 'para-cs'/'para-en' = single language")
    parser.add_argument("--rewrite", action="store_true", help="Also test baseline + LLM query rewriting")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    parser.add_argument("--log", action="store_true", help="Write report to test_logs/")
    parser.add_argument("--disable", default="",
                        help="Comma-separated heuristic names to disable on the heuristic path (ablation)")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Skip baseline runs (heuristic-only, for multi-model comparison)")
    parser.add_argument(
        "--quick", action="store_true",
        help="Use the curated quick-eval subsets in backend/eval/quick/ instead "
             "of the full datasets. Tier-2 sensitivity check, ~3-5 min wall.",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Concurrent search calls (ThreadPoolExecutor). Default 8. Set 1 for "
             "the legacy serial loop (deterministic timings).",
    )
    parser.add_argument(
        "--per-query-out", default="",
        help="Optional path: dump per-query pass/fail JSON for both heuristic + "
             "baseline. Used by tools/build_quick_eval.py.",
    )
    args = parser.parse_args()

    disabled = frozenset(n.strip() for n in args.disable.split(",") if n.strip())

    run_para_cs = args.only in (None, "para", "para-cs")
    run_para_en = args.only in (None, "para", "para-en")
    run_para = run_para_cs or run_para_en
    run_synth = args.only in (None, "synth")

    print("Loading models and DB...", flush=True)
    import warnings
    warnings.filterwarnings("ignore")
    from backend.config import embedding_model  # noqa: F401 — triggers model loading
    from backend import search as _search_module
    _search_module.VERBOSE = False

    from backend.search import search_documents, search_documents_baseline
    from backend.eval.run_full_eval import run_paraphrase_eval, run_synthetic_eval, print_comparison_report

    if args.rewrite:
        from backend.search import search_documents_rewrite

    if disabled:
        heuristic_fn = lambda q, n_results=15: search_documents(q, n_results=n_results, disabled=disabled)
        heuristic_label = f"heuristic[-{','.join(sorted(disabled))}]"
    else:
        heuristic_fn = search_documents
        heuristic_label = "heuristic"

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

    cs_para_path = QUICK_CS_FILE if args.quick else None  # None → run_paraphrase_eval default (CS)
    en_para_path = QUICK_EN_FILE if args.quick else EN_PARAPHRASES_FILE
    synth_path = QUICK_SYNTH_FILE if args.quick else None

    # Aggregated per-query buckets if the caller wants them dumped at the end.
    per_query_out: dict = {}

    def _stash_per_query(label: str, path_label: str, result: dict) -> None:
        if args.per_query_out and "per_query" in result:
            per_query_out.setdefault(label, {})[path_label] = result["per_query"]

    if run_para:
        def _run_para_block(path_or_none, lang_label):
            label = f"PARAPHRASE [{lang_label}]"
            print(f"\n[{heuristic_label}] Running paraphrase evaluation [{lang_label}]...")
            t0 = time.time()
            h = run_paraphrase_eval(verbose=args.verbose, search_fn=heuristic_fn,
                                    paraphrases_path=path_or_none,
                                    max_workers=args.workers)
            _stash_per_query(label, "heuristic", h)
            print(f"  Done in {time.time()-t0:.0f}s")
            out = ""
            if args.skip_baseline:
                h_pct = h.get("pct", 0)
                print(f"\nCOMPARISON: {label}: {heuristic_label} (heuristic-only)")
                print(f"{'Overall':<20} {h_pct:>11.1f}%")
                out += f"\n{label} heuristic-only: {h_pct:.1f}%\n"
            else:
                print(f"\n[baseline] Running paraphrase evaluation [{lang_label}]...")
                t0 = time.time()
                b = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_baseline,
                                        paraphrases_path=path_or_none,
                                        max_workers=args.workers)
                _stash_per_query(label, "baseline", b)
                print(f"  Done in {time.time()-t0:.0f}s")
                out += print_comparison_report(h, b, f"{label}: {heuristic_label} vs baseline")
                if args.rewrite:
                    print(f"\n[rewrite] Running paraphrase evaluation [{lang_label}]...")
                    t0 = time.time()
                    r = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_rewrite,
                                            paraphrases_path=path_or_none,
                                            max_workers=args.workers)
                    print(f"  Done in {time.time()-t0:.0f}s")
                    out += "\n" + print_comparison_report(b, r, f"{label}: baseline vs rewrite")
                    out += "\n" + print_comparison_report(h, r, f"{label}: heuristic vs rewrite")
            return out

        if run_para_cs:
            full_report += _run_para_block(cs_para_path, "CS")
        if run_para_en:
            full_report += _run_para_block(en_para_path, "EN")

    if run_synth:
        print(f"\n[{heuristic_label}] Running synthetic recall evaluation...")
        t0 = time.time()
        h_synth = run_synthetic_eval(verbose=args.verbose, search_fn=heuristic_fn,
                                     synthetic_path=synth_path,
                                     max_workers=args.workers)
        _stash_per_query("SYNTHETIC", "heuristic", h_synth)
        print(f"  Done in {time.time()-t0:.0f}s")

        if args.skip_baseline:
            h_pct = h_synth.get("pct", 0)
            print(f"\nCOMPARISON: SYNTHETIC: {heuristic_label} (heuristic-only)")
            print(f"{'Overall':<20} {h_pct:>11.1f}%")
            full_report += f"\nSYNTHETIC heuristic-only: {h_pct:.1f}%\n"
        else:
            print("\n[baseline] Running synthetic recall evaluation...")
            t0 = time.time()
            b_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents_baseline,
                                         synthetic_path=synth_path,
                                         max_workers=args.workers)
            _stash_per_query("SYNTHETIC", "baseline", b_synth)
            print(f"  Done in {time.time()-t0:.0f}s")

            full_report += "\n" + print_comparison_report(h_synth, b_synth, f"SYNTHETIC: {heuristic_label} vs baseline")

            if args.rewrite:
                print("\n[rewrite] Running synthetic recall evaluation...")
                t0 = time.time()
                r_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents_rewrite,
                                             synthetic_path=synth_path,
                                             max_workers=args.workers)
                print(f"  Done in {time.time()-t0:.0f}s")

                full_report += "\n" + print_comparison_report(b_synth, r_synth, "SYNTHETIC: baseline vs rewrite")
                full_report += "\n" + print_comparison_report(h_synth, r_synth, "SYNTHETIC: heuristic vs rewrite")

    if args.per_query_out and per_query_out:
        import json as _json
        with open(args.per_query_out, "w", encoding="utf-8") as _f:
            _json.dump(per_query_out, _f, ensure_ascii=False, indent=2)
        print(f"\nPer-query outcomes saved to {args.per_query_out}")

    if args.log and full_report:
        os.makedirs(LOG_DIR, exist_ok=True)
        ts = time.strftime("%d-%m-%Y-%H-%M-%S")
        if disabled:
            tag = "-".join(sorted(disabled))[:80]
            log_path = os.path.join(LOG_DIR, f"compare_ablate_{tag}_{ts}.log")
        elif run_para_en:
            log_path = os.path.join(LOG_DIR, f"compare_with_en_{ts}.log")
        else:
            log_path = os.path.join(LOG_DIR, f"compare_{ts}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(full_report)
        print(f"\nLog saved to {log_path}")


if __name__ == "__main__":
    main()
