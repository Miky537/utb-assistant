#!/usr/bin/env python3
"""Evaluate FAQ cache against a calibration set; write metrics + latency."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.faq_cache import lookup_faq


def compute_metrics(rows: list[dict]) -> dict:
    tp = sum(1 for r in rows if r["expected"] and r["predicted"] == r["expected"])
    fp = sum(1 for r in rows if r["predicted"] is not None and r["predicted"] != r["expected"])
    fn = sum(1 for r in rows if r["expected"] and r["predicted"] != r["expected"])
    tn = sum(1 for r in rows if r["expected"] is None and r["predicted"] is None)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fp_rate = fp / max(1, fp + tn)
    return {"precision": precision, "recall": recall, "fp_rate": fp_rate,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", type=Path,
                    default=Path(__file__).resolve().parent.parent / "evaluation" / "faq_cache_calibration.json")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent.parent / "evaluation" / "faq_cache_results.md")
    args = ap.parse_args()

    cal = json.loads(args.calibration.read_text(encoding="utf-8"))
    cal = [c for c in cal if isinstance(c, dict) and c.get("query")]  # skip _meta
    rows = []
    latencies_ms: list[float] = []
    for entry in cal:
        t0 = time.perf_counter()
        decision = lookup_faq(entry["query"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        predicted = decision["payload"]["canonical_id"] if decision["hit"] else None
        rows.append({
            "query": entry["query"],
            "kind": entry.get("kind", ""),
            "expected": entry.get("expected_canonical_id"),
            "predicted": predicted,
            "top1": decision["top1_score"],
            "top2": decision["top2_score"],
            "latency_ms": dt_ms,
        })

    metrics = compute_metrics(rows)
    p50 = statistics.median(latencies_ms)
    p95 = statistics.quantiles(latencies_ms, n=20)[18] if len(latencies_ms) >= 20 else max(latencies_ms)

    lines = [
        f"# FAQ cache evaluation",
        f"",
        f"Calibration set: `{args.calibration.name}` ({len(rows)} queries)",
        f"",
        f"## Metrics",
        f"- **Precision:** {metrics['precision']:.3f}",
        f"- **Recall:**    {metrics['recall']:.3f}",
        f"- **FP rate:**   {metrics['fp_rate']:.3f}",
        f"- Counts: TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} TN={metrics['tn']}",
        f"",
        f"## Latency (ms)",
        f"- p50: **{p50:.1f}** ms",
        f"- p95: **{p95:.1f}** ms",
        f"",
        f"## Per-query results",
        f"",
        f"| Query | Kind | Expected | Predicted | Top1 | Top2 | Latency ms |",
        f"|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        t1 = f"{r['top1']:.3f}" if r["top1"] is not None else "—"
        t2 = f"{r['top2']:.3f}" if r["top2"] is not None else "—"
        lines.append(f"| {r['query'][:60]} | {r['kind']} | {r['expected'] or '—'} | "
                     f"{r['predicted'] or '—'} | {t1} | {t2} | {r['latency_ms']:.1f} |")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✅ Written: {args.out}")
    print(f"   Precision={metrics['precision']:.3f}  Recall={metrics['recall']:.3f}  "
          f"FP={metrics['fp_rate']:.3f}  p50={p50:.1f}ms  p95={p95:.1f}ms")


if __name__ == "__main__":
    main()
