#!/usr/bin/env python3
"""
Rank heuristics by net eval impact (paraphrase + synthetic).

For each toggle in HEURISTIC_NAMES, runs paraphrase + synthetic eval with
only that heuristic disabled, then computes:

    net = synth_delta + 0.5 * para_delta

where deltas are measured against the full-heuristic baseline run (captured
once at the start of the sweep, so numbers are self-consistent).

Usage:
    python eval/rank_heuristics.py              # full sweep (~4.5h)
    python eval/rank_heuristics.py --only h1_query_expansion,h2_bm25_czech_norm
    python eval/rank_heuristics.py --skip-baseline  # reuse last baseline run
"""
import argparse
import json
import os
import sys
import time

try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "test_logs")
BASELINE_CACHE = os.path.join(LOG_DIR, "rank_baseline_cache.json")


HEURISTIC_NAMES = [
    # HIGH separability (14)
    "h1_query_expansion",
    "h3_contact_side_search",
    "h6_auth_studyoffice",
    "h7_auth_scholarship",
    "h8_auth_fees",
    "h9_auth_admissions",
    "h10_auth_programme",
    "h11_auth_programme_list",
    "h12_auth_study_rules",
    "h13_auth_calendar",
    "h16_programme_list_expansion",
    "h25_year_scoping",
    "h31_sole_result_floor",
    "h32_studyoffice_narrowing",
    # MEDIUM separability (10)
    "h2_bm25_czech_norm",
    "h4_admin_web_side_search",
    "h5_admin_contact_ce",
    "h18_studyoffice_pinning",
    "h19_admissions_pinning",
    "h20_subject_list",
    "h21_office_hours",
    "h22_admin_quality_filter",
    "h24_calendar_semester",
    "h26_studyoffice_section_dedup",
    # LOW separability group toggles (2)
    "ce_pipeline",
    "h14_h15_h17_diversity_caps",
    # Previously ungated helpers (now toggle-gated for ablation)
    "focus_studyoffice",
    "focus_programme",
    "orgpage_injection",
]


def _category_pct(breakdown: dict) -> dict:
    out = {}
    for k, v in (breakdown or {}).items():
        t = v.get("pass", 0) + v.get("fail", 0)
        out[k] = (100 * v.get("pass", 0) / t) if t else 0.0
    return out


def run_once(disabled_set, label: str):
    """Run paraphrase + synthetic with the given disabled set. Returns dict."""
    from search import search_documents
    from eval.run_full_eval import run_paraphrase_eval, run_synthetic_eval

    search_fn = lambda q, n_results=15: search_documents(
        q, n_results=n_results, disabled=disabled_set
    )

    print(f"  [{label}] paraphrase...", flush=True)
    t0 = time.time()
    para = run_paraphrase_eval(verbose=False, search_fn=search_fn)
    t_para = time.time() - t0
    print(f"    done in {t_para:.0f}s — {para['pct']:.1f}%", flush=True)

    print(f"  [{label}] synthetic...", flush=True)
    t0 = time.time()
    synth = run_synthetic_eval(verbose=False, search_fn=search_fn)
    t_synth = time.time() - t0
    print(f"    done in {t_synth:.0f}s — {synth['pct']:.1f}%", flush=True)

    return {
        "label": label,
        "para_pct": para["pct"],
        "synth_pct": synth["pct"],
        "para_by_type": _category_pct(para.get("by_type")),
        "synth_by_kind": _category_pct(synth.get("by_kind")),
        "elapsed_s": t_para + t_synth,
    }


def format_report(baseline: dict, results: list[dict]) -> str:
    lines = []
    ts = time.strftime("%d-%m-%Y %H:%M:%S")
    lines.append(f"# Heuristic Ranking by Net Eval Impact")
    lines.append(f"")
    lines.append(f"Generated: {ts}")
    lines.append(f"")
    lines.append(f"## Baseline (all heuristics ON)")
    lines.append(f"")
    lines.append(f"- Paraphrase: **{baseline['para_pct']:.1f}%**")
    lines.append(f"- Synthetic:  **{baseline['synth_pct']:.1f}%**")
    lines.append(f"")
    lines.append(f"## Ranking")
    lines.append(f"")
    lines.append(f"`net = synth_delta + 0.5 * para_delta` — positive net means removing the heuristic helps.")
    lines.append(f"")
    lines.append(f"| Rank | Heuristic | Para% | ΔPara | Synth% | ΔSynth | Net |")
    lines.append(f"|---:|:---|---:|---:|---:|---:|---:|")

    ranked = sorted(results, key=lambda r: -r["net"])
    for i, r in enumerate(ranked, 1):
        lines.append(
            f"| {i} | `{r['label']}` | "
            f"{r['para_pct']:.1f} | {r['para_delta']:+.1f} | "
            f"{r['synth_pct']:.1f} | {r['synth_delta']:+.1f} | "
            f"**{r['net']:+.2f}** |"
        )

    lines.append(f"")
    lines.append(f"## Top-10 per-category breakdowns")
    lines.append(f"")
    for r in ranked[:10]:
        lines.append(f"### `{r['label']}`  (net {r['net']:+.2f})")
        lines.append(f"")
        lines.append(f"**Paraphrase by type** (delta vs baseline):")
        lines.append(f"")
        for k in sorted(r["para_by_type"]):
            bv = baseline["para_by_type"].get(k, 0.0)
            rv = r["para_by_type"][k]
            lines.append(f"- {k}: {rv:.1f}% ({rv - bv:+.1f})")
        lines.append(f"")
        lines.append(f"**Synthetic by kind** (delta vs baseline):")
        lines.append(f"")
        for k in sorted(r["synth_by_kind"]):
            bv = baseline["synth_by_kind"].get(k, 0.0)
            rv = r["synth_by_kind"][k]
            lines.append(f"- {k}: {rv:.1f}% ({rv - bv:+.1f})")
        lines.append(f"")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Rank heuristics by net eval impact")
    parser.add_argument("--only", default="",
                        help="Comma-separated subset of heuristic names to run")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Reuse cached baseline from last run")
    args = parser.parse_args()

    print("Loading models and DB...", flush=True)
    import warnings
    warnings.filterwarnings("ignore")
    from config import embedding_model  # noqa: F401
    import search as _search_module
    _search_module.VERBOSE = False

    os.makedirs(LOG_DIR, exist_ok=True)

    names = HEURISTIC_NAMES
    if args.only:
        subset = {n.strip() for n in args.only.split(",") if n.strip()}
        names = [n for n in HEURISTIC_NAMES if n in subset]
        unknown = subset - set(HEURISTIC_NAMES)
        if unknown:
            print(f"WARNING: unknown heuristic names ignored: {sorted(unknown)}")

    # ── Baseline ─────────────────────────────────────────────────────────
    if args.skip_baseline and os.path.exists(BASELINE_CACHE):
        with open(BASELINE_CACHE, "r", encoding="utf-8") as f:
            baseline = json.load(f)
        print(f"Reusing cached baseline: para {baseline['para_pct']:.1f}% / synth {baseline['synth_pct']:.1f}%")
    else:
        print("\n=== BASELINE (full heuristics) ===", flush=True)
        baseline = run_once(frozenset(), "baseline")
        with open(BASELINE_CACHE, "w", encoding="utf-8") as f:
            json.dump(baseline, f, indent=2)

    # ── Per-heuristic runs ───────────────────────────────────────────────
    results = []
    total = len(names)
    sweep_start = time.time()

    for idx, name in enumerate(names, 1):
        print(f"\n=== [{idx}/{total}] disable {name} ===", flush=True)
        r = run_once(frozenset({name}), f"-{name}")
        r["para_delta"] = r["para_pct"] - baseline["para_pct"]
        r["synth_delta"] = r["synth_pct"] - baseline["synth_pct"]
        r["net"] = r["synth_delta"] + 0.5 * r["para_delta"]
        results.append(r)

        elapsed = time.time() - sweep_start
        avg = elapsed / idx
        eta_s = avg * (total - idx)
        print(f"  net {r['net']:+.2f}  (Δpara {r['para_delta']:+.1f}, Δsynth {r['synth_delta']:+.1f})")
        print(f"  elapsed {elapsed/60:.0f}m, ETA {eta_s/60:.0f}m")

        # Write partial report after every run so a crash keeps the work
        partial = format_report(baseline, results)
        ts = time.strftime("%d-%m-%Y-%H-%M-%S")
        partial_path = os.path.join(LOG_DIR, "heuristic_ranking_partial.md")
        with open(partial_path, "w", encoding="utf-8") as f:
            f.write(partial)

    # ── Final report ─────────────────────────────────────────────────────
    report = format_report(baseline, results)
    ts = time.strftime("%d-%m-%Y-%H-%M-%S")
    final_path = os.path.join(LOG_DIR, f"heuristic_ranking_{ts}.md")
    with open(final_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nFinal ranking written to {final_path}")

    # Console top-5 summary
    ranked = sorted(results, key=lambda r: -r["net"])
    print(f"\nTop 5 by net impact:")
    for i, r in enumerate(ranked[:5], 1):
        print(f"  {i}. {r['label']:<40} net {r['net']:+.2f}  "
              f"(Δpara {r['para_delta']:+.1f}, Δsynth {r['synth_delta']:+.1f})")


if __name__ == "__main__":
    main()
