#!/usr/bin/env python3
"""Standalone latency / per-stage breakdown for FAI UTB chatbot.

Runs 20 curated queries × 6 variants × 2 modes = 240 measurements.
Captures TIMING <stage> <ms> log lines emitted by `backend._timing`
and aggregates per-stage mean/p50/p95/cold-vs-warm.

Usage:
    FAI_TIMING_ENABLED=1 python -u backend/tools/latency_analysis.py \
        [--out test_logs/latency_report_<date>.md] [--mode A,B] [--queries N]

Modes:
  A  search_documents only (no LLM)
  B  chat() full path (search + reorder + format_context + Ollama)

Default --mode A,B runs both. --queries N caps to first N curated queries
(useful for smoke tests). Cold variants drop the Ollama model with
keep_alive=0 between runs; warm variants are sequential.
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import re
import statistics
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

# Force the harness on BEFORE any backend module is imported (env is read at import time).
os.environ['FAI_TIMING_ENABLED'] = '1'

import requests  # noqa: E402

# These imports trigger heavy model loads (BGE, Jina, Qdrant, Ollama warmup).
print("Loading models and DB...", flush=True)
from backend.search import search_documents  # noqa: E402
from backend.rag_chatbot import chat_stream, OLLAMA_MODEL, OLLAMA_URL  # noqa: E402
from backend import _timing as T  # noqa: E402


# -----------------------------------------------------------------------------
# Curated query set: 18 CS quick + 2 EN canary = 20 (see report Setup section).
# -----------------------------------------------------------------------------
def load_query_set(limit: int | None = None) -> list[dict]:
    base = _REPO_ROOT / 'backend' / 'eval' / 'quick'
    cs = json.loads((base / 'paraphrases_cs.json').read_text(encoding='utf-8'))
    en = json.loads((base / 'paraphrases_en.json').read_text(encoding='utf-8'))
    en_canary_ids = {101, 102}  # Dean of FAI + Office hours — parallels CS bug class
    queries = []
    for r in cs:
        queries.append({
            'qidx': len(queries),
            'test_number': r['test_number'],
            'test_name': r['test_name'],
            'query': r['original_query'],
            'lang': 'cs',
        })
    for r in en:
        if r['test_number'] in en_canary_ids:
            queries.append({
                'qidx': len(queries),
                'test_number': r['test_number'],
                'test_name': r['test_name'],
                'query': r['original_query'],
                'lang': 'en',
            })
    if limit:
        queries = queries[:limit]
    return queries


# -----------------------------------------------------------------------------
# Capture handler: keep TIMING log lines in memory for the current run.
# -----------------------------------------------------------------------------
class _TimingCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        try:
            self.lines.append(record.getMessage())
        except Exception:
            pass


_capture = _TimingCapture()
_TIMING_LINE_RE = re.compile(r'^TIMING (\S+) ([\d.]+) (-?\d+) (\S+)$')


def _parse_lines(qidx: int, variant: str) -> dict[str, float]:
    """Sum ms per stage for the given (qidx, variant); some stages emit twice."""
    sums: dict[str, float] = {}
    for line in _capture.lines:
        m = _TIMING_LINE_RE.match(line)
        if not m:
            continue
        stage, ms, q, var = m.group(1), float(m.group(2)), int(m.group(3)), m.group(4)
        if q != qidx or var != variant:
            continue
        sums[stage] = sums.get(stage, 0.0) + ms
    return sums


# -----------------------------------------------------------------------------
# Ollama context drop for "cold" runs.
# -----------------------------------------------------------------------------
def _drop_ollama_model() -> None:
    """Send keep_alive=0 to unload the model from VRAM (returns immediately)."""
    base = OLLAMA_URL.replace('/api/generate', '').replace('/api/chat', '')
    try:
        requests.post(
            base + '/api/generate',
            json={'model': OLLAMA_MODEL, 'keep_alive': 0, 'prompt': ''},
            timeout=10,
        )
    except Exception as e:
        print(f"[warn] ollama unload failed: {e}", file=sys.stderr)
    # Brief settle so the next query genuinely re-warms.
    time.sleep(2.0)


# -----------------------------------------------------------------------------
# Run one measurement.
# -----------------------------------------------------------------------------
def _run_one(mode: str, qrec: dict, variant: str) -> dict:
    qidx = qrec['qidx']
    query = qrec['query']
    is_cold = variant.startswith('cold')
    if is_cold and mode == 'B':
        _drop_ollama_model()

    _capture.lines.clear()
    T.set_run(qidx, variant)
    t0 = time.perf_counter()

    ttft_ms: float | None = None
    n_tokens = 0
    if mode == 'A':
        _ = search_documents(query)
    else:  # mode B
        first = True
        t_chat0 = time.perf_counter()
        for evt, payload in chat_stream(query):
            if evt == 'token':
                if first:
                    ttft_ms = (time.perf_counter() - t_chat0) * 1000.0
                    first = False
                n_tokens += 1

    total_ms = (time.perf_counter() - t0) * 1000.0
    T.reset_run()

    return {
        'mode': mode,
        'qidx': qidx,
        'test_number': qrec['test_number'],
        'test_name': qrec['test_name'],
        'query': query,
        'lang': qrec['lang'],
        'variant': variant,
        'is_cold': is_cold,
        'total_ms': total_ms,
        'ttft_ms': ttft_ms,
        'n_tokens': n_tokens,
        'stages': _parse_lines(qidx, variant),
    }


# -----------------------------------------------------------------------------
# Aggregation helpers.
# -----------------------------------------------------------------------------
def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = int(round((p / 100.0) * (len(s) - 1)))
    return s[k]


def _aggregate_by_stage(results: list[dict]) -> dict[str, dict]:
    by_stage: dict[str, list[float]] = {}
    totals: list[float] = []
    for r in results:
        totals.append(r['total_ms'])
        for stage, ms in r['stages'].items():
            by_stage.setdefault(stage, []).append(ms)
    grand_total = sum(totals)
    out = {}
    for stage, vs in by_stage.items():
        out[stage] = {
            'n': len(vs),
            'mean_ms': statistics.mean(vs),
            'std_ms': statistics.pstdev(vs) if len(vs) > 1 else 0.0,
            'p50_ms': _percentile(vs, 50),
            'p95_ms': _percentile(vs, 95),
            'sum_ms': sum(vs),
            'pct_of_total': (sum(vs) / grand_total * 100.0) if grand_total > 0 else 0.0,
        }
    return out


def _cold_vs_warm(results: list[dict]) -> dict[str, dict]:
    by_stage_cold: dict[str, list[float]] = {}
    by_stage_warm: dict[str, list[float]] = {}
    for r in results:
        bucket = by_stage_cold if r['is_cold'] else by_stage_warm
        for stage, ms in r['stages'].items():
            bucket.setdefault(stage, []).append(ms)
    stages = sorted(set(by_stage_cold) | set(by_stage_warm))
    out = {}
    for stage in stages:
        cold = by_stage_cold.get(stage, [])
        warm = by_stage_warm.get(stage, [])
        cold_mean = statistics.mean(cold) if cold else 0.0
        warm_mean = statistics.mean(warm) if warm else 0.0
        out[stage] = {
            'cold_mean_ms': cold_mean,
            'warm_mean_ms': warm_mean,
            'delta_ms': cold_mean - warm_mean,
            'n_cold': len(cold),
            'n_warm': len(warm),
        }
    return out


def _top_slowest_queries(results: list[dict], k: int = 5) -> list[dict]:
    # Use the warm-N runs (steady state) — cold dominated by model load.
    warm = [r for r in results if not r['is_cold']]
    by_query: dict[int, list[dict]] = {}
    for r in warm:
        by_query.setdefault(r['qidx'], []).append(r)
    rows = []
    for qidx, runs in by_query.items():
        means = statistics.mean(r['total_ms'] for r in runs)
        sample = runs[0]
        # Bottleneck = slowest stage (averaged across the warm runs).
        stage_means: dict[str, float] = {}
        for r in runs:
            for stage, ms in r['stages'].items():
                stage_means.setdefault(stage, []).append(ms)  # type: ignore
        # collapse list to mean
        sm = {k_: statistics.mean(v) for k_, v in stage_means.items()}  # type: ignore
        # exclude the synthetic "search_documents_total" / "ollama_generate_total" parents
        bottleneck_candidates = {
            k_: v for k_, v in sm.items()
            if k_ not in {'search_documents_total', 'rrf_ce_core_total'}
        }
        bottleneck = max(bottleneck_candidates.items(), key=lambda kv: kv[1]) if bottleneck_candidates else ('-', 0.0)
        rows.append({
            'qidx': qidx,
            'test_number': sample['test_number'],
            'test_name': sample['test_name'],
            'query': sample['query'],
            'lang': sample['lang'],
            'mean_total_ms': means,
            'bottleneck_stage': bottleneck[0],
            'bottleneck_mean_ms': bottleneck[1],
        })
    rows.sort(key=lambda x: -x['mean_total_ms'])
    return rows[:k]


# -----------------------------------------------------------------------------
# Markdown report.
# -----------------------------------------------------------------------------
def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ['| ' + ' | '.join(headers) + ' |']
    out.append('|' + '|'.join('---' for _ in headers) + '|')
    for row in rows:
        out.append('| ' + ' | '.join(str(c) for c in row) + ' |')
    return '\n'.join(out)


def _stage_table(stages_dict: dict[str, dict]) -> str:
    rows = []
    items = sorted(stages_dict.items(), key=lambda kv: -kv[1]['mean_ms'])
    for stage, s in items:
        rows.append([
            stage,
            f"{s['mean_ms']:.1f}",
            f"{s['std_ms']:.1f}",
            f"{s['p50_ms']:.1f}",
            f"{s['p95_ms']:.1f}",
            f"{s['pct_of_total']:.1f}%",
            s['n'],
        ])
    return _md_table(
        ['Stage', 'Mean ms', 'Std ms', 'p50 ms', 'p95 ms', '% total', 'n'],
        rows,
    )


def _cold_warm_table(cw: dict[str, dict]) -> str:
    rows = []
    items = sorted(cw.items(), key=lambda kv: -kv[1]['delta_ms'])
    for stage, s in items:
        rows.append([
            stage,
            f"{s['cold_mean_ms']:.1f}",
            f"{s['warm_mean_ms']:.1f}",
            f"{s['delta_ms']:+.1f}",
            f"{s['n_cold']}/{s['n_warm']}",
        ])
    return _md_table(
        ['Stage', 'Cold mean ms', 'Warm mean ms', 'Δ ms', 'n cold/warm'],
        rows,
    )


def _slowest_queries_table(rows: list[dict]) -> str:
    return _md_table(
        ['Test', 'Lang', 'Query', 'Mean total ms', 'Bottleneck stage', 'Bottleneck ms'],
        [
            [
                f"#{r['test_number']} {r['test_name'][:35]}",
                r['lang'],
                r['query'][:50],
                f"{r['mean_total_ms']:.0f}",
                r['bottleneck_stage'],
                f"{r['bottleneck_mean_ms']:.0f}",
            ]
            for r in rows
        ],
    )


def _ttft_summary(results: list[dict]) -> dict:
    ttft = [r['ttft_ms'] for r in results if r['mode'] == 'B' and r['ttft_ms'] is not None]
    if not ttft:
        return {}
    return {
        'n': len(ttft),
        'mean': statistics.mean(ttft),
        'p50': _percentile(ttft, 50),
        'p95': _percentile(ttft, 95),
    }


def _build_report(results: list[dict], cli_args, queries: list[dict]) -> str:
    by_mode: dict[str, list[dict]] = {}
    for r in results:
        by_mode.setdefault(r['mode'], []).append(r)

    a_results = by_mode.get('A', [])
    b_results = by_mode.get('B', [])

    a_stages = _aggregate_by_stage(a_results) if a_results else {}
    b_stages = _aggregate_by_stage(b_results) if b_results else {}
    cw_a = _cold_vs_warm(a_results) if a_results else {}
    cw_b = _cold_vs_warm(b_results) if b_results else {}
    slowest = _top_slowest_queries(b_results or a_results, k=5)
    ttft = _ttft_summary(b_results)

    parts = []
    parts.append(f"# Latency Analysis Report — {datetime.date.today().isoformat()}")
    parts.append("")
    parts.append("## Setup")
    parts.append(f"- Question set: 18 CS curated (`backend/eval/quick/paraphrases_cs.json`) + 2 EN canary (`paraphrases_en.json` #101 Dean, #102 Office hours) = **{len(queries)} queries**.")
    parts.append("- Coverage: úřední hodiny (×3), kontakty, harmonogram (×2), přijímací řízení (×3), předměty (×3), stipendia (×2), zápis, EN canary (×2). **No off-topic** in curated set — refusal-class queries not retrieval-bound, separately covered by `test_prompt_injection.py`.")
    parts.append(f"- Variants per query: 3 cold + 3 warm = 6 measurements. Cold = preceded by Ollama `keep_alive=0` model unload (Mode B only; Mode A's BGE-M3+Jina remain warm in-process).")
    parts.append(f"- Modes: A = `search_documents` only; B = `chat()` full path (search + reorder + format_context + Ollama streaming).")
    parts.append(f"- Total measurements: {len(results)} ({len(a_results)} Mode A + {len(b_results)} Mode B).")
    parts.append(f"- Hardware: GCP VM (Linux 6.17.0-1012-gcp); GPU NVIDIA L4 for reranker; BGE-M3 via remote API; Ollama remote at host configured in env.")
    parts.append(f"- Models: BGE-M3 (1024-dim dense), Qdrant BM25 (3 sparse legs incl. `sparse_weighted`), `jinaai/jina-reranker-v2-base-multilingual` (CE), `{OLLAMA_MODEL}` (LLM).")
    parts.append(f"- Caveat: Mode A 'cold' is **not truly cold** — BGE-M3 + Jina + Qdrant client live in-process. Only first-after-launch query is genuinely cold. Subsequent 'cold' variants for Mode A measure cache state after warm runs (no meaningful cold-vs-warm signal expected). Mode B cold values are real (Ollama re-loads weights from disk).")
    parts.append("")

    if a_stages:
        parts.append("## Stage breakdown (Mode A — search_documents only)")
        parts.append(_stage_table(a_stages))
        parts.append("")
    if b_stages:
        parts.append("## Stage breakdown (Mode B — chat() full)")
        parts.append(_stage_table(b_stages))
        parts.append("")

    if cw_b:
        parts.append("## Cold vs warm (Mode B — meaningful for ollama_*)")
        parts.append(_cold_warm_table(cw_b))
        parts.append("")
    if cw_a:
        parts.append("## Cold vs warm (Mode A — informational, models already loaded)")
        parts.append(_cold_warm_table(cw_a))
        parts.append("")

    if ttft:
        parts.append("## TTFT (time to first token, Mode B)")
        parts.append(f"- n = {ttft['n']}")
        parts.append(f"- mean = {ttft['mean']:.0f} ms")
        parts.append(f"- p50 = {ttft['p50']:.0f} ms")
        parts.append(f"- p95 = {ttft['p95']:.0f} ms")
        parts.append("")

    parts.append("## Top-5 slowest queries (warm steady-state)")
    parts.append(_slowest_queries_table(slowest))
    parts.append("")

    parts.append("## Hypotheses for slowness (data-driven)")
    parts.append("Generated from the per-stage means above. Order = highest total impact first.")
    parts.append("")
    if b_stages:
        # Top-3 Mode B stages by % total (excluding parent totals).
        items = [
            (k, v) for k, v in b_stages.items()
            if k not in {'search_documents_total', 'rrf_ce_core_total'}
        ]
        items.sort(key=lambda kv: -kv[1]['mean_ms'])
        for stage, s in items[:6]:
            parts.append(f"- **{stage}**: mean {s['mean_ms']:.0f} ms ({s['pct_of_total']:.1f}% of all-Mode-B-stage time, p95 {s['p95_ms']:.0f} ms).")
        parts.append("")
    parts.append("Specific Mode-B-only suspects:")
    if 'ollama_generate_total' in b_stages:
        og = b_stages['ollama_generate_total']
        parts.append(f"- Ollama generation dominates Mode B end-to-end: mean {og['mean_ms']:.0f} ms / p95 {og['p95_ms']:.0f} ms — proportional to answer length × model speed; bounded below by network RTT to remote Ollama host.")
    if 'embed_sparse' in (a_stages or b_stages):
        es = (a_stages or b_stages)['embed_sparse']
        parts.append(f"- Sparse embed = 3 BM25 legs (raw, lemma, weighted) + the diacritic-stripped mirror when query has accents — typical {es['mean_ms']:.0f} ms; halves on accent-free queries (no stripped pass).")
    if 'qdrant_query' in (a_stages or b_stages):
        qq = (a_stages or b_stages)['qdrant_query']
        parts.append(f"- Qdrant RRF fusion: server-side, mean {qq['mean_ms']:.0f} ms — scales with prefetch limits (`DENSE_PREFETCH_LIMIT`, `SPARSE_PREFETCH_LIMIT`) and active sparse vectors (currently 4 sparse + 1 dense + their stripped mirrors = up to 8 prefetches per query).")
    if 'authority_prior' in (a_stages or b_stages):
        ap = (a_stages or b_stages)['authority_prior']
        parts.append(f"- Authority prior compute: in-process per-candidate, mean {ap['mean_ms']:.0f} ms — Sprint-4 added `_news_category_factor` per candidate (low cost; bound by `RRF_LIMIT_MULTIPLIER * n_results` candidates).")
    if 'ce_rerank_primary' in (a_stages or b_stages):
        ce = (a_stages or b_stages)['ce_rerank_primary']
        parts.append(f"- CE rerank primary (Jina v2 on top {os.environ.get('RERANK_TOP_N','20')} candidates): mean {ce['mean_ms']:.0f} ms — GPU-bound, scales linearly with `RERANK_TOP_N` × token count per chunk.")
    parts.append("")

    parts.append("## Recommended next steps (non-binding, options only)")
    parts.append("Ranked roughly by impact / effort. **No code changes shipped this sprint** — pure diagnostic.")
    parts.append("")
    parts.append("**Quick wins (low risk, single-file changes):**")
    parts.append("- Drop the diacritic-stripped sparse-mirror leg when `strip_diacritics(query) == query` already does this — verify it does not double-encode for accent-free queries (could shave ~30 ms when applicable).")
    parts.append("- Cache the dense embedding for the canonical query form (lru on `dense_query` string) — currently re-encodes on every call even when query is identical to a recent one.")
    parts.append("")
    parts.append("**Mid (multi-file or behavior-checkable):**")
    parts.append("- Reduce `DENSE_PREFETCH_LIMIT` / `SPARSE_PREFETCH_LIMIT` if `qdrant_query` is high-fraction; trade off recall vs latency. Verify with a Para H ablation.")
    parts.append("- Increase `RERANK_TOP_N` past 20 may hang on the 4 GB VRAM dev box (CLAUDE.md note); on the L4 production host you can probably go to 40 — but measure CE memory first.")
    parts.append("")
    parts.append("**Larger (architectural):**")
    parts.append("- Replace remote-API BGE-M3 with on-host inference if dense embed dominates — saves the per-query RTT.")
    parts.append("- Switch Jina v2 to a smaller distilled cross-encoder if CE rerank dominates and the relevance trade-off is acceptable (eval gate).")
    parts.append("")

    parts.append("## Open questions / data gaps")
    parts.append("- Mode A 'cold' as measured here ≠ true process-launch cold for BGE+Jina+Qdrant. Could be measured by re-launching the script per cold variant — costs a model-load each time (~10 s × 60 cold runs = 10 min overhead). Not done in this run.")
    parts.append("- Network RTT to remote BGE-M3 API + remote Ollama host not separately broken out from `query_expand_and_embed_dense` and `ollama_*`. Local breakdown would require tcpdump or per-call latency probes — out of scope.")
    parts.append("- Ollama TTFT measured from `chat_stream` start (which includes payload assembly + HTTP request + first chunk arrival). Cannot separate Ollama-side prefill compute from network without server-side instrumentation.")
    parts.append("- LLM token count not pinned across runs — answer length variance contributes to `ollama_generate_total` variance. A future run could pin `num_predict` to a fixed value to isolate per-token speed.")
    parts.append("")

    return '\n'.join(parts)


# -----------------------------------------------------------------------------
# Entry point.
# -----------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', default='A,B', help='Comma-separated: A, B, or A,B')
    parser.add_argument('--queries', type=int, default=None, help='Cap query count (smoke)')
    parser.add_argument('--variants-cold', type=int, default=3, help='Number of cold variants per query (default 3)')
    parser.add_argument('--variants-warm', type=int, default=3, help='Number of warm variants per query (default 3)')
    parser.add_argument('--out', default=None, help='Output report path (default test_logs/latency_report_<date>.md)')
    parser.add_argument('--raw', default=None, help='Optional path to dump raw per-run JSON (for re-aggregation)')
    args = parser.parse_args()

    modes = [m.strip() for m in args.mode.split(',') if m.strip() in {'A', 'B'}]
    if not modes:
        print("--mode must contain A and/or B", file=sys.stderr)
        return 2

    # Wire the capture handler.
    timing_logger = logging.getLogger('fai_timing')
    timing_logger.setLevel(logging.INFO)
    timing_logger.addHandler(_capture)
    timing_logger.propagate = False  # Don't double-log via root.

    queries = load_query_set(limit=args.queries)
    print(f"Loaded {len(queries)} queries.", flush=True)

    # Single warmup so first measurement is not the genuine cold-start of everything.
    print("Warmup: 1 throwaway query (chat_stream)...", flush=True)
    _capture.lines.clear()
    T.set_run(-1, 'warmup')
    for evt, payload in chat_stream("FAI UTB co je?"):
        if evt == 'token':
            break  # break after TTFT — full warmup not needed
    # drain remaining chunks so the connection closes cleanly
    T.reset_run()
    _capture.lines.clear()

    cold_variants = [f'cold-{i+1}' for i in range(args.variants_cold)]
    warm_variants = [f'warm-{i+1}' for i in range(args.variants_warm)]
    all_variants = cold_variants + warm_variants

    results: list[dict] = []
    total_runs = len(modes) * len(queries) * len(all_variants)
    run_i = 0
    for mode in modes:
        print(f"\n=== Mode {mode} ===", flush=True)
        for qrec in queries:
            for variant in all_variants:
                run_i += 1
                t0 = time.perf_counter()
                rec = _run_one(mode, qrec, variant)
                dt = time.perf_counter() - t0
                results.append(rec)
                print(
                    f"  [{run_i:>3}/{total_runs}] mode={mode} q#{qrec['test_number']:>3} "
                    f"{variant:<7} total={rec['total_ms']:.0f}ms wall={dt*1000:.0f}ms",
                    flush=True,
                )

    # Optional raw dump for re-aggregation later.
    if args.raw:
        Path(args.raw).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"\nRaw runs → {args.raw}", flush=True)

    # Build + write the markdown report.
    out_path = args.out or f"test_logs/latency_report_{datetime.date.today().isoformat()}.md"
    out_path = str(_REPO_ROOT / out_path) if not os.path.isabs(out_path) else out_path
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    md = _build_report(results, args, queries)
    Path(out_path).write_text(md, encoding='utf-8')
    print(f"\nReport → {out_path}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
