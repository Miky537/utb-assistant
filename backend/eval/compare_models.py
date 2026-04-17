#!/usr/bin/env python3
"""
Multi-model LLM comparison: runs paraphrase, synthetic, and faithfulness
eval for each configured model and appends results to EVAL_RESULTS.md.

All models share one Ollama endpoint (OLLAMA_TUNNEL_URL from constants.py,
overridable via env OLLAMA_TUNNEL_URL). Retrieval (embeddings, Qdrant,
reranker) stays constant — only the LLM model changes.

Faithfulness uses a fixed judge model (OLLAMA_JUDGE_MODEL_DEFAULT) for fair
cross-model comparison. Answers are generated with the tested model, then
ALL answers are judged in a separate phase to minimize Ollama model swaps.

Usage:
    python -u eval/compare_models.py                       # all models
    python -u eval/compare_models.py --only llama3.1:8b    # single model
    python -u eval/compare_models.py --skip-faith          # skip faithfulness (faster)
    python -u eval/compare_models.py --faith-batch 30      # smaller batches (default 50)
    python -u eval/compare_models.py --dry-run             # print plan, don't run
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.constants import (
    OLLAMA_TUNNEL_URL, OLLAMA_COMPARE_MODELS,
    OLLAMA_JUDGE_MODEL_DEFAULT,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(PROJECT_DIR, "test_logs")
FAITH_FILE = os.path.join(EVAL_DIR, "faithfulness_results.json")
EVAL_RESULTS_MD = os.path.join(PROJECT_DIR, "backend", "docs", "EVAL_RESULTS.md")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_name(model: str) -> str:
    """Model name -> filesystem-safe string."""
    return re.sub(r'[^a-zA-Z0-9._-]', '_', model)


def _check_bge_api(timeout: float = 15) -> bool:
    """Verify BGE-M3 embedding API is reachable before starting eval."""
    from backend.bge_client import BgeM3Embedder
    embedder = BgeM3Embedder()
    url = embedder.api_url
    print(f"  BGE-M3 API ({url})...", end="", flush=True)
    if embedder.is_available():
        print(" OK", flush=True)
        return True
    print(" UNREACHABLE", flush=True)
    return False


def _fetch_available_models(tunnel_url: str, timeout: float = 15) -> list[str] | None:
    """Fetch model list from Ollama /api/tags (single HTTP call)."""
    import requests as _req
    base = tunnel_url.split("/api/")[0] if "/api/" in tunnel_url else tunnel_url.rstrip("/")
    tags_url = base + "/api/tags"
    try:
        resp = _req.get(tags_url, timeout=timeout)
        resp.raise_for_status()
        return [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception as e:
        print(f"  ERROR: cannot reach {tags_url} ({e})")
        return None


def _warmup_model(tunnel_url: str, model: str, timeout: float = 120):
    """Send a trivial request to load the model into Ollama GPU memory."""
    import requests as _req
    base = tunnel_url.split("/api/")[0] if "/api/" in tunnel_url else tunnel_url.rstrip("/")
    chat_url = base + "/api/chat"
    print(f"  Warming up {model}...", end="", flush=True)
    t0 = time.time()
    try:
        _req.post(chat_url, json={
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
            "think": False,
            "options": {"num_predict": 1},
        }, timeout=timeout)
        print(f" OK ({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        print(f" FAILED ({e})", flush=True)


def _find_newest_log(pattern: str, after_ts: float) -> str | None:
    """Find the newest log file matching glob pattern, created after timestamp."""
    matches = glob.glob(os.path.join(LOG_DIR, pattern))
    candidates = [(p, os.path.getmtime(p)) for p in matches if os.path.getmtime(p) > after_ts]
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[1])[0]


def _run(cmd: list[str], env_override: dict, label: str) -> tuple[int, str]:
    """Run subprocess with env overrides, print output in real time."""
    env = os.environ.copy()
    env.update(env_override)

    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'─'*60}\n", flush=True)

    proc = subprocess.Popen(
        cmd, env=env, cwd=PROJECT_DIR,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )

    output_lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        output_lines.append(line)

    proc.wait()
    return proc.returncode, "".join(output_lines)


# ---------------------------------------------------------------------------
# Result parsers
# ---------------------------------------------------------------------------

def _parse_compare_output(output: str, skip_baseline: bool = False) -> dict:
    """Extract Para(H), Para(B), Synth(H), Synth(B) from compare_variants stdout."""
    results = {}

    if skip_baseline:
        # Heuristic-only mode: "Overall        XX.X%" (single value)
        for m in re.finditer(r"COMPARISON:\s+(PARAPHRASE|SYNTHETIC).*?\n\s*Overall\s+([\d.]+)%",
                             output, re.DOTALL):
            metric = m.group(1)
            heur = float(m.group(2))
            if "PARA" in metric:
                results["para_h"] = heur
            else:
                results["synth_h"] = heur
        return results

    # Full mode with baseline: "Overall  XX.X%  YY.Y%  +Z.Z%"
    blocks = re.split(r"COMPARISON:\s+", output)
    for block in blocks:
        is_para = block.startswith("PARAPHRASE")
        is_synth = block.startswith("SYNTHETIC")
        if not is_para and not is_synth:
            continue
        m = re.search(r"Overall\s+([\d.]+)%\s+([\d.]+)%", block)
        if m:
            heur = float(m.group(1))
            base = float(m.group(2))
            if is_para:
                results["para_h"] = heur
                results["para_b"] = base
            else:
                results["synth_h"] = heur
                results["synth_b"] = base
    return results


def _parse_faithfulness(path: str) -> dict:
    """Read faithfulness JSON and compute stats."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    total = sum(1 for r in data if r["verdict"] in ("faithful", "partial", "unfaithful"))
    faithful = sum(1 for r in data if r["verdict"] == "faithful")
    partial = sum(1 for r in data if r["verdict"] == "partial")
    unfaithful = sum(1 for r in data if r["verdict"] == "unfaithful")
    return {
        "faith_pct": round(100 * faithful / total, 1) if total else None,
        "faithful": faithful,
        "partial": partial,
        "unfaithful": unfaithful,
        "total": total,
    }


# ---------------------------------------------------------------------------
# EVAL_RESULTS.md writer
# ---------------------------------------------------------------------------

MODEL_COMPARISON_HEADER = """
## Model comparison (LLM swap, retrieval constant)

Judge: qwen3:14b (zvolen pro nejlepší porozumění češtině).

| Datum       | Model                | Para(H) | Para(B) | Synth(H) | Synth(B) | Faith%  | Log                | Poznámka |
|---          |---                   |--:      |--:      |--:       |--:       |--:      |---                 |---       |
"""


def _append_eval_row(model: str, results: dict, log_path: str | None):
    """Append a result row to the Model comparison section in EVAL_RESULTS.md."""
    date = time.strftime("%Y-%m-%d")
    para_h = f"{results['para_h']:.1f}" if "para_h" in results else "—"
    para_b = f"{results['para_b']:.1f}" if "para_b" in results else "—"
    synth_h = f"{results['synth_h']:.1f}" if "synth_h" in results else "—"
    synth_b = f"{results['synth_b']:.1f}" if "synth_b" in results else "—"
    faith = results.get("faith_pct")
    faith_str = f"{faith:.1f}" if faith is not None else "—"

    rel_log = ""
    if log_path:
        rel_log = f"`{os.path.relpath(log_path, PROJECT_DIR)}`"

    row = (
        f"| {date}  | {model:<20s} | {para_h:>7s} | {para_b:>7s} "
        f"| {synth_h:>8s} | {synth_b:>8s} | {faith_str:>7s} | {rel_log:<18s} | |"
    )

    with open(EVAL_RESULTS_MD, "r", encoding="utf-8") as f:
        content = f.read()

    if "## Model comparison" not in content:
        content = content.rstrip() + "\n" + MODEL_COMPARISON_HEADER

    lines = content.split("\n")
    insert_idx = len(lines)
    in_section = False
    for i, line in enumerate(lines):
        if "## Model comparison" in line:
            in_section = True
        elif in_section and line.startswith("##"):
            insert_idx = i
            break
        elif in_section and line.startswith("|"):
            insert_idx = i + 1

    lines.insert(insert_idx, row)

    with open(EVAL_RESULTS_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  -> Row appended to EVAL_RESULTS.md")


# ---------------------------------------------------------------------------
# Baseline (run once, reuse for all models)
# ---------------------------------------------------------------------------

def run_baseline_once(tunnel_url: str) -> dict:
    """Run baseline eval once (LLM-independent). Returns cached Para(B)/Synth(B)."""
    print(f"\n{'='*60}")
    print(f"  BASELINE (LLM-independent, run once)")
    print(f"{'='*60}")

    if not _check_bge_api():
        print("  ERROR: BGE-M3 API not reachable. Cannot run baseline.")
        print("  Start the BGE server and retry.")
        sys.exit(1)

    # Use any model — baseline doesn't call LLM. Pick the first available.
    env = {
        "OLLAMA_URL": tunnel_url,
        "OLLAMA_MODEL": OLLAMA_COMPARE_MODELS[0],
    }

    rc, output = _run(
        [sys.executable, "-u", "backend/eval/compare_variants.py", "--log"],
        env, "[baseline] Full A/B (heuristic vs baseline)"
    )

    if rc != 0:
        print(f"  WARNING: baseline compare_variants.py failed (rc={rc})")

    parsed = _parse_compare_output(output, skip_baseline=False)
    baseline = {}
    if "para_b" in parsed:
        baseline["para_b"] = parsed["para_b"]
    if "synth_b" in parsed:
        baseline["synth_b"] = parsed["synth_b"]

    print(f"\n  Baseline results: Para(B)={baseline.get('para_b','?')}%, "
          f"Synth(B)={baseline.get('synth_b','?')}%")
    return baseline


# ---------------------------------------------------------------------------
# Single model run
# ---------------------------------------------------------------------------

def run_model(model: str, tunnel_url: str, judge_model: str,
              skip_faith: bool = False, faith_batch: int = 50) -> dict:
    """Run full eval suite for one model. Returns aggregated results."""
    safe = _safe_name(model)
    env = {
        "OLLAMA_URL": tunnel_url,
        "OLLAMA_MODEL": model,
    }
    results = {}

    # ── 0. BGE health check ────────────────────────────────────────────
    if not _check_bge_api():
        print(f"  SKIPPING {model} — BGE-M3 API not reachable (would fall back to local CPU)")
        return {"skipped": True, "reason": "bge_api_down"}

    # ── 1. Warmup ────────────────────────────────────────────────────────
    _warmup_model(tunnel_url, model)

    # ── 2. Paraphrase + Synthetic (heuristic only, baseline already cached) ─
    ts_before = time.time()
    rc, output = _run(
        [sys.executable, "-u", "backend/eval/compare_variants.py", "--log", "--skip-baseline"],
        env, f"[{model}] Paraphrase + Synthetic (heuristic-only)"
    )

    if rc != 0:
        print(f"  WARNING: compare_variants.py exited with rc={rc}")
        results["compare_error"] = True

    parsed = _parse_compare_output(output, skip_baseline=True)
    results.update(parsed)

    if not parsed and rc != 0:
        print(f"  ERROR: No results parsed from compare_variants.py")

    # Rename log to include model name
    compare_log = _find_newest_log("compare_*.log", ts_before)
    if compare_log:
        dirname = os.path.dirname(compare_log)
        basename = os.path.basename(compare_log).replace("compare_", f"compare_{safe}_", 1)
        new_name = os.path.join(dirname, basename)
        os.rename(compare_log, new_name)
        compare_log = new_name

    # ── 3. Faithfulness (two-phase: answer with tested model, judge with fixed model)
    if not skip_faith:
        faith_env = {
            "OLLAMA_URL": tunnel_url,
            "OLLAMA_MODEL": model,
            "OLLAMA_JUDGE_MODEL": judge_model,
            "OLLAMA_JUDGE_URL": tunnel_url,
        }

        # Backup existing faithfulness results
        faith_backup = None
        if os.path.exists(FAITH_FILE):
            faith_backup = FAITH_FILE + f".backup_{safe}"
            shutil.copy2(FAITH_FILE, faith_backup)

        try:
            # Start fresh for this model
            if os.path.exists(FAITH_FILE):
                os.remove(FAITH_FILE)

            # Run in auto-continuing batches until done
            batch_num = 0
            while True:
                batch_num += 1
                rc, output = _run(
                    [sys.executable, "-u", "backend/eval/run_faithfulness_eval.py",
                     "--all", "--batch", str(faith_batch), "--auto"],
                    faith_env, f"[{model}] Faithfulness batch #{batch_num}"
                )
                if "already evaluated" in output:
                    break
                if rc != 0:
                    print(f"  WARNING: faithfulness batch failed (rc={rc})")
                    break

            # Save model-specific results
            faith_model_path = os.path.join(EVAL_DIR, f"faithfulness_results_{safe}.json")
            if os.path.exists(FAITH_FILE):
                shutil.copy2(FAITH_FILE, faith_model_path)

            faith_stats = _parse_faithfulness(FAITH_FILE)
            results.update(faith_stats)

        finally:
            # Always restore original faithfulness results
            if os.path.exists(FAITH_FILE):
                os.remove(FAITH_FILE)
            if faith_backup and os.path.exists(faith_backup):
                shutil.move(faith_backup, FAITH_FILE)

    # ── 4. Record in EVAL_RESULTS.md ─────────────────────────────────────
    _append_eval_row(model, results, compare_log)

    return results


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(all_results: dict[str, dict], baseline: dict):
    """Print final comparison table across all models."""
    print(f"\n\n{'='*70}")
    print(f"  FINAL MODEL COMPARISON SUMMARY")
    print(f"  Judge: {OLLAMA_JUDGE_MODEL_DEFAULT}")
    print(f"{'='*70}\n")

    header = f"{'Model':<22s} {'Para(H)':>8s} {'Para(B)':>8s} {'Synth(H)':>9s} {'Synth(B)':>9s} {'Faith%':>8s}"
    print(header)
    print("-" * len(header))

    pb = f"{baseline['para_b']:.1f}%" if "para_b" in baseline else "—"
    sb = f"{baseline['synth_b']:.1f}%" if "synth_b" in baseline else "—"

    for model, res in all_results.items():
        if res.get("skipped"):
            print(f"{model:<22s} {'SKIPPED':>8s}")
            continue
        ph = f"{res['para_h']:.1f}%" if "para_h" in res else "—"
        sh = f"{res['synth_h']:.1f}%" if "synth_h" in res else "—"
        f_ = f"{res['faith_pct']:.1f}%" if res.get("faith_pct") is not None else "—"
        print(f"{model:<22s} {ph:>8s} {pb:>8s} {sh:>9s} {sb:>9s} {f_:>8s}")

    print(f"\n  Para(B) / Synth(B) are LLM-independent (single baseline run).")
    print(f"\n{'='*70}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Multi-model LLM comparison eval",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--only", help="Run only this model (exact name from OLLAMA_COMPARE_MODELS)")
    parser.add_argument("--skip-faith", action="store_true",
                        help="Skip faithfulness eval (much faster)")
    parser.add_argument("--faith-batch", type=int, default=50,
                        help="Faithfulness batch size (default: 50)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan without running")
    args = parser.parse_args()

    # Resolve tunnel URL: env override > constants.py
    tunnel_url = os.getenv("OLLAMA_TUNNEL_URL", OLLAMA_TUNNEL_URL)
    if not tunnel_url:
        print("ERROR: OLLAMA_TUNNEL_URL not set (constants.py or env var).")
        sys.exit(1)

    # Normalize URL — ensure /api/generate suffix
    if "/api/" not in tunnel_url:
        tunnel_url = tunnel_url.rstrip("/") + "/api/generate"

    judge_model = os.getenv("OLLAMA_JUDGE_MODEL", OLLAMA_JUDGE_MODEL_DEFAULT)

    models = list(OLLAMA_COMPARE_MODELS)

    if args.only:
        if args.only not in models:
            print(f"ERROR: model '{args.only}' not in OLLAMA_COMPARE_MODELS.")
            print(f"  Available: {models}")
            sys.exit(1)
        models = [args.only]

    # ── Plan ─────────────────────────────────────────────────────────────
    print(f"\n  Tunnel:  {tunnel_url}")
    print(f"  Judge:   {judge_model}")
    print(f"  Models:  {len(models)} — {models}")
    print(f"  Faith:   {'YES' if not args.skip_faith else 'NO'}")
    print(f"  Per model: para (131q) + synth (187q), heuristic-only")
    print(f"  Baseline: run once (LLM-independent)")
    if not args.skip_faith:
        print(f"  Faithfulness: ~330q in batches of {args.faith_batch}")
        print(f"  Two-phase: all answers first, then all judging (2 model swaps per model)")

    # ── Health check — single /api/tags call ─────────────────────────────
    print(f"\n  Checking tunnel + models...", flush=True)
    available = _fetch_available_models(tunnel_url)
    if available is None:
        print("  ERROR: Tunnel unreachable. Aborting.")
        if not args.dry_run:
            sys.exit(1)
    else:
        all_needed = set(models) | {judge_model}
        for m in sorted(all_needed):
            found = m in available or m.split(":")[0] in [a.split(":")[0] for a in available]
            status = "OK" if found else "MISSING"
            print(f"    {m:<22s} {status}")

    if args.dry_run:
        print("\nDRY RUN — no evals executed.")
        return

    os.makedirs(LOG_DIR, exist_ok=True)

    # ── Baseline (once) ──────────────────────────────────────────────────
    t_total = time.time()
    baseline = run_baseline_once(tunnel_url)

    # ── Per-model evals ──────────────────────────────────────────────────
    all_results = {}

    for i, model in enumerate(models, 1):
        print(f"\n\n{'='*60}")
        print(f"  [{i}/{len(models)}] {model}")
        print(f"{'='*60}")

        t_model = time.time()
        results = run_model(model, tunnel_url, judge_model,
                            skip_faith=args.skip_faith,
                            faith_batch=args.faith_batch)
        # Merge cached baseline
        results.update(baseline)
        elapsed = time.time() - t_model
        print(f"\n  [{model}] done in {elapsed/60:.1f} min")

        all_results[model] = results

    total_elapsed = time.time() - t_total
    print(f"\n  Total elapsed: {total_elapsed/60:.1f} min")

    print_summary(all_results, baseline)


if __name__ == "__main__":
    main()
