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
    parser.add_argument("--only", choices=["para", "synth"], help="Run only one eval type")
    parser.add_argument("--rewrite", action="store_true", help="Also test baseline + LLM query rewriting")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    parser.add_argument("--log", action="store_true", help="Write report to test_logs/")
    parser.add_argument("--disable", default="",
                        help="Comma-separated heuristic names to disable on the heuristic path (ablation)")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Skip baseline runs (heuristic-only, for multi-model comparison)")
    args = parser.parse_args()

    disabled = frozenset(n.strip() for n in args.disable.split(",") if n.strip())

    run_para = args.only in (None, "para")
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

    if run_para:
        print(f"\n[{heuristic_label}] Running paraphrase evaluation...")
        t0 = time.time()
        h_para = run_paraphrase_eval(verbose=args.verbose, search_fn=heuristic_fn)
        print(f"  Done in {time.time()-t0:.0f}s")

        if args.skip_baseline:
            # Heuristic-only mode: emit parseable summary without baseline
            h_pct = h_para.get("pct", 0)
            print(f"\nCOMPARISON: PARAPHRASE: {heuristic_label} (heuristic-only)")
            print(f"{'Overall':<20} {h_pct:>11.1f}%")
            full_report += f"\nPARAPHRASE heuristic-only: {h_pct:.1f}%\n"
        else:
            print("\n[baseline] Running paraphrase evaluation...")
            t0 = time.time()
            b_para = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_baseline)
            print(f"  Done in {time.time()-t0:.0f}s")

            full_report += print_comparison_report(h_para, b_para, f"PARAPHRASE: {heuristic_label} vs baseline")

            if args.rewrite:
                print("\n[rewrite] Running paraphrase evaluation...")
                t0 = time.time()
                r_para = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_rewrite)
                print(f"  Done in {time.time()-t0:.0f}s")

                full_report += "\n" + print_comparison_report(b_para, r_para, "PARAPHRASE: baseline vs rewrite")
                full_report += "\n" + print_comparison_report(h_para, r_para, "PARAPHRASE: heuristic vs rewrite")

    if run_synth:
        print(f"\n[{heuristic_label}] Running synthetic recall evaluation...")
        t0 = time.time()
        h_synth = run_synthetic_eval(verbose=args.verbose, search_fn=heuristic_fn)
        print(f"  Done in {time.time()-t0:.0f}s")

        if args.skip_baseline:
            h_pct = h_synth.get("pct", 0)
            print(f"\nCOMPARISON: SYNTHETIC: {heuristic_label} (heuristic-only)")
            print(f"{'Overall':<20} {h_pct:>11.1f}%")
            full_report += f"\nSYNTHETIC heuristic-only: {h_pct:.1f}%\n"
        else:
            print("\n[baseline] Running synthetic recall evaluation...")
            t0 = time.time()
            b_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents_baseline)
            print(f"  Done in {time.time()-t0:.0f}s")

            full_report += "\n" + print_comparison_report(h_synth, b_synth, f"SYNTHETIC: {heuristic_label} vs baseline")

            if args.rewrite:
                print("\n[rewrite] Running synthetic recall evaluation...")
                t0 = time.time()
                r_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents_rewrite)
                print(f"  Done in {time.time()-t0:.0f}s")

                full_report += "\n" + print_comparison_report(b_synth, r_synth, "SYNTHETIC: baseline vs rewrite")
                full_report += "\n" + print_comparison_report(h_synth, r_synth, "SYNTHETIC: heuristic vs rewrite")

    if args.log and full_report:
        os.makedirs(LOG_DIR, exist_ok=True)
        ts = time.strftime("%d-%m-%Y-%H-%M-%S")
        if disabled:
            tag = "-".join(sorted(disabled))[:80]
            log_path = os.path.join(LOG_DIR, f"compare_ablate_{tag}_{ts}.log")
        else:
            log_path = os.path.join(LOG_DIR, f"compare_{ts}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(full_report)
        print(f"\nLog saved to {log_path}")


if __name__ == "__main__":
    main()
