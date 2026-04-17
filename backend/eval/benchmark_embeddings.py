#!/usr/bin/env python3
"""
Compare embedding models by measuring query-document similarity discrimination.

Takes synthetic eval queries (with known source_chunk_id), fetches chunk text
from Qdrant, embeds query+chunk with both models, and compares:
  - Relevant similarity: cosine(query, correct_chunk)
  - Irrelevant similarity: cosine(query, random_chunk)
  - Discrimination gap: relevant - irrelevant (higher = better retrieval)

Usage:
    python eval/benchmark_embeddings.py --limit 50
    python eval/benchmark_embeddings.py --limit 50 --api-url <url>
"""
import argparse
import json
import os
import sys
import time
import random
import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.constants import BGE_M3_API_URL_DEFAULT as BGE_M3_URL


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def embed_bge_m3(texts: list[str], api_url: str) -> list[list[float]]:
    """Embed texts via professor's BGE-M3 API."""
    resp = requests.post(api_url, json={"texts": texts}, timeout=60)
    resp.raise_for_status()
    return resp.json()["embeddings"]


def embed_e5(texts: list[str], model, prefix: str) -> list[list[float]]:
    """Embed texts with local E5-large-instruct."""
    prefixed = [prefix + t for t in texts]
    vecs = model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
    return vecs.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50, help="Number of queries to test")
    parser.add_argument("--api-url", default=BGE_M3_URL, help="BGE-M3 API endpoint")
    args = parser.parse_args()

    # Load synthetic questions
    eval_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(eval_dir, "synthetic_questions.json"), encoding="utf-8") as f:
        synth = json.load(f)

    # Sample a subset
    random.seed(42)
    sample = random.sample(synth, min(args.limit, len(synth)))
    chunk_ids = [q["source_chunk_id"] for q in sample]

    print(f"Loading models and Qdrant...")
    import warnings
    warnings.filterwarnings("ignore")
    from backend.constants import E5_QUERY_PREFIX, E5_PASSAGE_PREFIX, COLLECTION_NAME
    from backend.config import embedding_model, client

    # Fetch chunk texts from Qdrant
    print(f"Fetching {len(chunk_ids)} chunks from Qdrant...")
    points = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=chunk_ids,
        with_payload=["text", "title", "content_kind"],
        with_vectors=False,
    )
    chunk_map = {str(p.id): p.payload.get("text", "") for p in points}

    # Filter to queries where we found the chunk
    valid = [(q, chunk_map[q["source_chunk_id"]])
             for q in sample if q["source_chunk_id"] in chunk_map and chunk_map[q["source_chunk_id"]]]
    print(f"  Found {len(valid)}/{len(sample)} chunks in DB")

    if len(valid) < 10:
        print("Too few valid queries, aborting.")
        return

    # Prepare random irrelevant chunks (pick chunks for wrong queries)
    random.shuffle(valid)
    irrelevant_chunks = [valid[(i + len(valid)//2) % len(valid)][1] for i in range(len(valid))]

    queries = [q["question"] for q, _ in valid]
    relevant_texts = [t for _, t in valid]
    content_kinds = [q.get("content_kind", "unknown") for q, _ in valid]

    # --- E5-large-instruct ---
    print(f"\nEmbedding {len(queries)} queries + {len(queries)*2} chunks with E5-large-instruct...")
    t0 = time.time()
    q_vecs_e5 = embed_e5(queries, embedding_model, E5_QUERY_PREFIX)
    rel_vecs_e5 = embed_e5(relevant_texts, embedding_model, E5_PASSAGE_PREFIX)
    irr_vecs_e5 = embed_e5(irrelevant_chunks, embedding_model, E5_PASSAGE_PREFIX)
    e5_time = time.time() - t0
    print(f"  E5 done in {e5_time:.1f}s")

    # --- BGE-M3 via API ---
    print(f"\nEmbedding {len(queries)} queries + {len(queries)*2} chunks with BGE-M3 (API)...")
    t0 = time.time()
    batch_size = 32
    q_vecs_bge, rel_vecs_bge, irr_vecs_bge = [], [], []

    for i in range(0, len(queries), batch_size):
        q_vecs_bge.extend(embed_bge_m3(queries[i:i+batch_size], args.api_url))
    for i in range(0, len(relevant_texts), batch_size):
        rel_vecs_bge.extend(embed_bge_m3(relevant_texts[i:i+batch_size], args.api_url))
    for i in range(0, len(irrelevant_chunks), batch_size):
        irr_vecs_bge.extend(embed_bge_m3(irrelevant_chunks[i:i+batch_size], args.api_url))
    bge_time = time.time() - t0
    print(f"  BGE-M3 done in {bge_time:.1f}s")

    # --- Compute similarities ---
    e5_rel_sims, e5_irr_sims = [], []
    bge_rel_sims, bge_irr_sims = [], []

    for i in range(len(valid)):
        e5_rel_sims.append(cosine_sim(q_vecs_e5[i], rel_vecs_e5[i]))
        e5_irr_sims.append(cosine_sim(q_vecs_e5[i], irr_vecs_e5[i]))
        bge_rel_sims.append(cosine_sim(q_vecs_bge[i], rel_vecs_bge[i]))
        bge_irr_sims.append(cosine_sim(q_vecs_bge[i], irr_vecs_bge[i]))

    # --- Per content_kind breakdown ---
    kind_stats = {}
    for i in range(len(valid)):
        ck = content_kinds[i]
        if ck not in kind_stats:
            kind_stats[ck] = {"e5_rel": [], "e5_irr": [], "bge_rel": [], "bge_irr": []}
        kind_stats[ck]["e5_rel"].append(e5_rel_sims[i])
        kind_stats[ck]["e5_irr"].append(e5_irr_sims[i])
        kind_stats[ck]["bge_rel"].append(bge_rel_sims[i])
        kind_stats[ck]["bge_irr"].append(bge_irr_sims[i])

    # --- Report ---
    print("\n" + "="*70)
    print("EMBEDDING MODEL COMPARISON: E5-large-instruct vs BGE-M3")
    print("="*70)
    print(f"Queries tested: {len(valid)}")
    print(f"E5 time: {e5_time:.1f}s (local GPU)  |  BGE-M3 time: {bge_time:.1f}s (API)")

    def report_block(label, rel_sims, irr_sims):
        rel_mean = np.mean(rel_sims)
        irr_mean = np.mean(irr_sims)
        gap = rel_mean - irr_mean
        return f"  {label:20s}  rel={rel_mean:.4f}  irr={irr_mean:.4f}  gap={gap:.4f}"

    print(f"\n{'':22s}  {'Relevant':>8s}  {'Irrelevant':>10s}  {'Gap':>8s}")
    print("-"*58)
    print(report_block("E5-large-instruct", e5_rel_sims, e5_irr_sims))
    print(report_block("BGE-M3", bge_rel_sims, bge_irr_sims))

    # E5 wins vs BGE wins
    e5_wins, bge_wins, ties = 0, 0, 0
    for i in range(len(valid)):
        e5_gap = e5_rel_sims[i] - e5_irr_sims[i]
        bge_gap = bge_rel_sims[i] - bge_irr_sims[i]
        if e5_gap > bge_gap + 0.005:
            e5_wins += 1
        elif bge_gap > e5_gap + 0.005:
            bge_wins += 1
        else:
            ties += 1

    print(f"\nPer-query discrimination wins:")
    print(f"  E5 better: {e5_wins}  |  BGE-M3 better: {bge_wins}  |  Tie: {ties}")

    print(f"\nPer content_kind breakdown:")
    print(f"  {'Kind':25s} {'N':>4s}  {'E5 gap':>8s}  {'BGE gap':>8s}  {'Winner':>8s}")
    print("  " + "-"*60)
    for ck in sorted(kind_stats.keys(), key=lambda k: -len(kind_stats[k]["e5_rel"])):
        s = kind_stats[ck]
        n = len(s["e5_rel"])
        if n < 3:
            continue
        e5_gap = np.mean(s["e5_rel"]) - np.mean(s["e5_irr"])
        bge_gap = np.mean(s["bge_rel"]) - np.mean(s["bge_irr"])
        winner = "E5" if e5_gap > bge_gap + 0.005 else ("BGE-M3" if bge_gap > e5_gap + 0.005 else "~tie")
        print(f"  {ck:25s} {n:4d}  {e5_gap:8.4f}  {bge_gap:8.4f}  {winner:>8s}")

    print("="*70)


if __name__ == "__main__":
    main()
