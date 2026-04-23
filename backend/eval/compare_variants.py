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

    if run_para:
        EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
        EN_PARAPHRASES_FILE = os.path.join(EVAL_DIR, "paraphrases_en.json")

        def _run_para_block(path_or_none, lang_label):
            label = f"PARAPHRASE [{lang_label}]"
            print(f"\n[{heuristic_label}] Running paraphrase evaluation [{lang_label}]...")
            t0 = time.time()
            h = run_paraphrase_eval(verbose=args.verbose, search_fn=heuristic_fn,
                                    paraphrases_path=path_or_none)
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
                                        paraphrases_path=path_or_none)
                print(f"  Done in {time.time()-t0:.0f}s")
                out += print_comparison_report(h, b, f"{label}: {heuristic_label} vs baseline")
                if args.rewrite:
                    print(f"\n[rewrite] Running paraphrase evaluation [{lang_label}]...")
                    t0 = time.time()
                    r = run_paraphrase_eval(verbose=args.verbose, search_fn=search_documents_rewrite,
                                            paraphrases_path=path_or_none)
                    print(f"  Done in {time.time()-t0:.0f}s")
                    out += "\n" + print_comparison_report(b, r, f"{label}: baseline vs rewrite")
                    out += "\n" + print_comparison_report(h, r, f"{label}: heuristic vs rewrite")
            return out

        if run_para_cs:
            full_report += _run_para_block(None, "CS")
        if run_para_en:
            full_report += _run_para_block(EN_PARAPHRASES_FILE, "EN")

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
        elif run_para_en:
            log_path = os.path.join(LOG_DIR, f"compare_with_en_{ts}.log")
        else:
            log_path = os.path.join(LOG_DIR, f"compare_{ts}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(full_report)
        print(f"\nLog saved to {log_path}")


if __name__ == "__main__":
    main()
