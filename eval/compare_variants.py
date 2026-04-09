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
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "test_logs")


def main():
    parser = argparse.ArgumentParser(description="A/B comparison: heuristic vs baseline vs rewrite")
    parser.add_argument("--only", choices=["para", "synth"], help="Run only one eval type")
    parser.add_argument("--rewrite", action="store_true", help="Also test baseline + LLM query rewriting")
    parser.add_argument("--bge", action="store_true", help="Also test BGE-M3 embeddings (requires fai_utb_bge collection)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    parser.add_argument("--log", action="store_true", help="Write report to test_logs/")
    args = parser.parse_args()

    run_para = args.only in (None, "para")
    run_synth = args.only in (None, "synth")

    print("Loading models and DB...")
    import warnings
    warnings.filterwarnings("ignore")
    from config import embedding_model  # noqa: F401 — triggers model loading
    import search as _search_module
    _search_module.VERBOSE = False

    from search import search_documents, search_documents_baseline
    from eval.run_full_eval import run_paraphrase_eval, run_synthetic_eval, print_comparison_report

    if args.rewrite:
        from search import search_documents_rewrite
    if args.bge:
        from search import search_documents_bge

    full_report = ""

    if run_para:
        print("\n[heuristic] Running paraphrase evaluation...")
        t0 = time.time()
        h_para = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents)
        print(f"  Done in {time.time()-t0:.0f}s")

        print("\n[baseline] Running paraphrase evaluation...")
        t0 = time.time()
        b_para = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_baseline)
        print(f"  Done in {time.time()-t0:.0f}s")

        full_report += print_comparison_report(h_para, b_para, "PARAPHRASE: heuristic vs baseline")

        if args.rewrite:
            print("\n[rewrite] Running paraphrase evaluation...")
            t0 = time.time()
            r_para = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_rewrite)
            print(f"  Done in {time.time()-t0:.0f}s")

            full_report += "\n" + print_comparison_report(b_para, r_para, "PARAPHRASE: baseline vs rewrite")
            full_report += "\n" + print_comparison_report(h_para, r_para, "PARAPHRASE: heuristic vs rewrite")

        if args.bge:
            print("\n[bge-m3] Running paraphrase evaluation...")
            t0 = time.time()
            bge_para = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_bge)
            print(f"  Done in {time.time()-t0:.0f}s")

            full_report += "\n" + print_comparison_report(b_para, bge_para, "PARAPHRASE: baseline(E5) vs BGE-M3")
            full_report += "\n" + print_comparison_report(h_para, bge_para, "PARAPHRASE: heuristic vs BGE-M3")

    if run_synth:
        print("\n[heuristic] Running synthetic recall evaluation...")
        t0 = time.time()
        h_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents)
        print(f"  Done in {time.time()-t0:.0f}s")

        print("\n[baseline] Running synthetic recall evaluation...")
        t0 = time.time()
        b_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents_baseline)
        print(f"  Done in {time.time()-t0:.0f}s")

        full_report += "\n" + print_comparison_report(h_synth, b_synth, "SYNTHETIC: heuristic vs baseline")

        if args.rewrite:
            print("\n[rewrite] Running synthetic recall evaluation...")
            t0 = time.time()
            r_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents_rewrite)
            print(f"  Done in {time.time()-t0:.0f}s")

            full_report += "\n" + print_comparison_report(b_synth, r_synth, "SYNTHETIC: baseline vs rewrite")
            full_report += "\n" + print_comparison_report(h_synth, r_synth, "SYNTHETIC: heuristic vs rewrite")

        if args.bge:
            print("\n[bge-m3] Running synthetic recall evaluation...")
            t0 = time.time()
            bge_synth = run_synthetic_eval(verbose=args.verbose, search_fn=search_documents_bge)
            print(f"  Done in {time.time()-t0:.0f}s")

            full_report += "\n" + print_comparison_report(b_synth, bge_synth, "SYNTHETIC: baseline(E5) vs BGE-M3")
            full_report += "\n" + print_comparison_report(h_synth, bge_synth, "SYNTHETIC: heuristic vs BGE-M3")

    if args.log and full_report:
        os.makedirs(LOG_DIR, exist_ok=True)
        ts = time.strftime("%d-%m-%Y-%H-%M-%S")
        log_path = os.path.join(LOG_DIR, f"compare_{ts}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(full_report)
        print(f"\nLog saved to {log_path}")


if __name__ == "__main__":
    main()
