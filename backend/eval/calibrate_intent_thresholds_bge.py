"""Calibrate BGE-M3 intent thresholds by ranking eval queries against anchor sets.

Embeds the existing intent anchor lists with BGE-M3, embeds all 413 eval queries,
and prints the top-30 queries by max-similarity for each intent. The natural cut
between true positives and false positives is the new threshold.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.bge_client import BgeM3Embedder
from backend.intent import (
    _OFFICE_HOURS_ANCHORS,
    _CONTACT_ANCHORS,
    _SPECIFIC_TOPIC_ANCHORS,
)


def load_eval_queries() -> list[str]:
    root = Path(__file__).resolve().parent
    queries: list[str] = []

    para = json.loads((root / "paraphrases.json").read_text(encoding="utf-8"))
    for entry in para:
        queries.append(entry["original_query"])
        for v in entry.get("variants", []):
            queries.append(v["query"])

    synth = json.loads((root / "synthetic_questions.json").read_text(encoding="utf-8"))
    for entry in synth:
        queries.append(entry["question"])

    seen = set()
    deduped = []
    for q in queries:
        if q not in seen:
            seen.add(q)
            deduped.append(q)
    return deduped


def rank_against_anchors(
    name: str,
    anchors: list[str],
    queries: list[str],
    q_vecs: np.ndarray,
    embedder: BgeM3Embedder,
    top_n: int = 30,
) -> None:
    a_vecs = np.asarray(embedder.encode(anchors))
    a_vecs /= np.linalg.norm(a_vecs, axis=1, keepdims=True) + 1e-12
    sims = q_vecs @ a_vecs.T
    max_sims = sims.max(axis=1)
    order = np.argsort(-max_sims)

    print()
    print("=" * 78)
    print(f"INTENT: {name}  (anchors: {len(anchors)})")
    print("=" * 78)
    print(f"sim range over {len(queries)} queries: "
          f"min={max_sims.min():.3f}  max={max_sims.max():.3f}  "
          f"mean={max_sims.mean():.3f}  median={np.median(max_sims):.3f}")
    print()
    print(f"TOP {top_n} (find natural cut between real {name} and unrelated):")
    print("-" * 78)
    for rank, idx in enumerate(order[:top_n], 1):
        print(f"{rank:2d}. {max_sims[idx]:.3f}  {queries[idx]}")
    print("-" * 78)
    print(f"NEXT 10 (for context, ranks {top_n + 1}-{top_n + 10}):")
    for rank, idx in enumerate(order[top_n:top_n + 10], top_n + 1):
        print(f"{rank:2d}. {max_sims[idx]:.3f}  {queries[idx]}")


def main() -> None:
    queries = load_eval_queries()
    print(f"loaded {len(queries)} unique eval queries")

    embedder = BgeM3Embedder()
    print("encoding queries with BGE-M3...")
    q_vecs = np.asarray(embedder.encode(queries))
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-12

    rank_against_anchors("office_hours", _OFFICE_HOURS_ANCHORS, queries, q_vecs, embedder)
    rank_against_anchors("contact", _CONTACT_ANCHORS, queries, q_vecs, embedder)
    rank_against_anchors("specific_topic", _SPECIFIC_TOPIC_ANCHORS, queries, q_vecs, embedder)


if __name__ == "__main__":
    main()
