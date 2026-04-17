#!/usr/bin/env python3
"""
Contextual Retrieval Experiment
===============================
Tests whether LLM-generated chunk descriptions improve retrieval quality.
Targets a small subset of documents (~50-100 chunks) for quick evaluation.

Usage:
    python experiment_contextual.py --dry-run    # preview descriptions
    python experiment_contextual.py --apply      # generate + re-embed + upsert
    python experiment_contextual.py --revert     # restore original embeddings
"""

import argparse
import hashlib
import json
import re
import sys
import time
import uuid
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Imports from existing pipeline
# ---------------------------------------------------------------------------
from constants import (
    COLLECTION_NAME, DENSE_VECTOR_SIZE,
    E5_PASSAGE_PREFIX, E5_MAX_SEQ_LENGTH,
    EMBEDDING_MODEL_NAME, SPARSE_MODEL_NAME,
    OLLAMA_DEFAULT_URL, OLLAMA_DEFAULT_MODEL,
    INDEXING_BATCH_SIZE,
)
from chunking import _build_document_chunks, _chunk_metadata
from text_utils import lemmatize_text
from update_pipeline import load_web_content, stable_uuid, hash_payload
from pdf_extraction import load_pdfs

# ---------------------------------------------------------------------------
# Target document selection
# ---------------------------------------------------------------------------

# Exact web page IDs to target (from URL inspection)
TARGET_WEB_IDS = {
    "web_2132",    # Úřední hodiny studijního oddělení
    "web_610",     # Studijní oddělení (main page)
    "web_612",     # Kontakty studijního oddělení
}

# Exact PDF document IDs (mdocs numbers) — pages of "Pravidla průběhu studia"
TARGET_PDF_MDOCS = {
    "28108",       # SD doplňující pravidla (credit rules, progression)
}

TARGET_PROGRAM_NAMES = [
    "softwarové inženýrství",  # SWI Bc. course list
]

# ---------------------------------------------------------------------------
# LLM description generation
# ---------------------------------------------------------------------------

CONTEXT_PROMPT_TEMPLATE = """<document>
{doc_text}
</document>

Toto je úryvek z výše uvedeného dokumentu:
<chunk>
{chunk_text}
</chunk>

Napiš stručný kontext (1-2 věty v češtině), který vysvětlí, o čem tento úryvek pojednává v rámci celého dokumentu. Kontext by měl pomoci čtenáři pochopit, kam úryvek patří, aniž by opakoval jeho obsah. Odpověz POUZE kontextem, bez úvodu ani vysvětlení."""

DOC_TEXT_MAX_CHARS = 4000


def generate_context_description(
    doc_text: str,
    chunk_text: str,
    ollama_url: str,
    ollama_model: str,
    timeout: int = 30,
) -> str | None:
    """Call Ollama to generate a 1-2 sentence contextual description."""
    prompt = CONTEXT_PROMPT_TEMPLATE.format(
        doc_text=doc_text[:DOC_TEXT_MAX_CHARS],
        chunk_text=chunk_text,
    )
    try:
        resp = requests.post(
            ollama_url,
            json={
                "model": ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 150},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        print(f"      ⚠ LLM call failed: {e}")
        return None


def prepend_context(chunk_text: str, description: str) -> str:
    """Prepend [KONTEXT: ...] to chunk text, after any existing prefix lines."""
    # The chunk text starts with prefix lines (Název:, Sekce:, etc.)
    # followed by a blank line, then the body. Insert context after the prefix.
    parts = chunk_text.split("\n\n", 1)
    if len(parts) == 2:
        prefix, body = parts
        return f"{prefix}\n\n[KONTEXT: {description}]\n\n{body}"
    else:
        return f"[KONTEXT: {description}]\n\n{chunk_text}"


# ---------------------------------------------------------------------------
# Document loading and filtering
# ---------------------------------------------------------------------------

def load_target_documents(content_file: Path, pdf_dir: Path) -> list[dict]:
    """Load and filter documents to only the experiment targets."""
    targets = []

    # Web documents — match by exact doc ID
    web_docs = load_web_content(content_file)
    for doc in web_docs:
        if doc['id'] in TARGET_WEB_IDS:
            targets.append(doc)
            print(f"   ✓ Web: {doc['id']} — {doc['title'][:60]}")

    # PDF documents — match by mdocs number in the doc ID
    pdf_docs = load_pdfs(pdf_dir)
    for doc in pdf_docs:
        doc_id = doc.get('id', '')
        if any(f"mdocs_{m}" in doc_id for m in TARGET_PDF_MDOCS):
            targets.append(doc)
            print(f"   ✓ PDF: {doc['id']} — {doc['title'][:60]}")

    # Study program documents
    try:
        from scrape_programs import build_program_chunks
        program_docs = build_program_chunks()
        for doc in program_docs:
            title = doc.get('title', '').lower()
            if any(pat in title for pat in TARGET_PROGRAM_NAMES):
                targets.append(doc)
                print(f"   ✓ Program: {doc['id']} — {doc['title'][:60]}")
    except Exception as e:
        print(f"   ⚠ Could not load programs: {e}")

    return targets


# ---------------------------------------------------------------------------
# Core experiment logic
# ---------------------------------------------------------------------------

def run_experiment(
    mode: str,
    content_file: Path,
    pdf_dir: Path,
    ollama_url: str,
    ollama_model: str,
    collection_name: str,
):
    # 1. Load target documents
    print("\n📥 Loading target documents...")
    targets = load_target_documents(content_file, pdf_dir)
    if not targets:
        print("❌ No target documents found!")
        sys.exit(1)
    print(f"\n   Found {len(targets)} target documents")

    # 2. Chunk them
    print("\n📝 Chunking target documents...")
    all_chunks = []  # (doc, chunk_id, chunk_info, local_index, total_chunks)
    for doc in targets:
        raw_chunks = _build_document_chunks(doc)
        for local_index, chunk_info in enumerate(raw_chunks):
            if not chunk_info['text']:
                continue
            chunk_id = f"{doc['id']}_{chunk_info['suffix']}"
            all_chunks.append((doc, chunk_id, chunk_info, local_index, len(raw_chunks)))

    print(f"   Total chunks: {len(all_chunks)}")
    if len(all_chunks) < 5 or len(all_chunks) > 500:
        print(f"⚠ Unexpected chunk count ({len(all_chunks)}), check target filters")

    # 3. Generate contextual descriptions (only in --apply and --dry-run)
    if mode in ("apply", "dry-run"):
        print(f"\n🤖 Generating contextual descriptions via {ollama_model}...")
        descriptions = {}  # chunk_id -> description
        for i, (doc, chunk_id, chunk_info, _, _) in enumerate(all_chunks):
            doc_text = doc.get('text', '') or doc.get('narrative_text', '')
            chunk_text = chunk_info['text']
            print(f"   [{i+1}/{len(all_chunks)}] {chunk_id[:50]}...", end=" ", flush=True)

            t0 = time.perf_counter()
            desc = generate_context_description(
                doc_text, chunk_text, ollama_url, ollama_model
            )
            elapsed = time.perf_counter() - t0

            if desc:
                descriptions[chunk_id] = desc
                print(f"✓ ({elapsed:.1f}s, {len(desc)} chars)")
                if mode == "dry-run":
                    print(f"      [KONTEXT: {desc}]")
                    print()
            else:
                print(f"✗ (skipped)")

        print(f"\n   Generated {len(descriptions)}/{len(all_chunks)} descriptions")

        if mode == "dry-run":
            print("\n🏁 Dry run complete — no changes made to Qdrant.")
            return

    # 4. Load models (only for --apply and --revert)
    print("\n🔄 Loading embedding models...")
    from sentence_transformers import SentenceTransformer
    from fastembed import SparseTextEmbedding

    dense_model = SentenceTransformer(EMBEDDING_MODEL_NAME, trust_remote_code=True)
    dense_model.max_seq_length = E5_MAX_SEQ_LENGTH
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    print("   ✅ Models loaded")

    # 5. Connect to Qdrant
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct, SparseVector
    import os

    qdrant_url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    client = QdrantClient(url=qdrant_url, timeout=120)
    print(f"   ✅ Connected to Qdrant at {qdrant_url}")

    # 6. Build points and upsert
    print(f"\n{'🔄 Applying contextual descriptions' if mode == 'apply' else '⏪ Reverting to original embeddings'}...")

    manifest = []  # track modified chunks for revert
    points_batch = []

    for i, (doc, chunk_id, chunk_info, local_index, total_chunks) in enumerate(all_chunks):
        chunk_text = chunk_info['text']

        # Apply contextual description if available
        if mode == "apply" and chunk_id in descriptions:
            chunk_text = prepend_context(chunk_text, descriptions[chunk_id])

        # Build metadata
        meta = _chunk_metadata(doc, local_index, total_chunks, chunk_info.get('meta', {}))
        content_hash = hash_payload({
            'schema': f"ctx_experiment_v1" if mode == "apply" else 5,
            'text': chunk_text,
            'meta': meta,
        })

        # Embed
        prefixed = E5_PASSAGE_PREFIX + chunk_text
        dense_vec = dense_model.encode([prefixed], show_progress_bar=False)[0].tolist()
        sparse_vec = list(sparse_model.embed([chunk_text]))[0]
        lemmatized = lemmatize_text(chunk_text)
        sparse_lemma_vec = list(sparse_model.embed([lemmatized]))[0]

        points_batch.append(PointStruct(
            id=stable_uuid(chunk_id),
            vector={
                "dense": dense_vec,
                "sparse": SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist(),
                ),
                "sparse_lemma": SparseVector(
                    indices=sparse_lemma_vec.indices.tolist(),
                    values=sparse_lemma_vec.values.tolist(),
                ),
            },
            payload={
                **meta,
                "text": chunk_text,
                "string_id": chunk_id,
                "content_hash": content_hash,
            },
        ))

        manifest.append({
            "chunk_id": chunk_id,
            "uuid": stable_uuid(chunk_id),
            "mode": mode,
            "has_context": mode == "apply" and chunk_id in descriptions,
        })

        # Batch upsert
        if len(points_batch) >= INDEXING_BATCH_SIZE:
            client.upsert(collection_name=collection_name, points=points_batch)
            print(f"   Upserted batch ({i+1}/{len(all_chunks)})")
            points_batch = []

    # Flush remaining
    if points_batch:
        client.upsert(collection_name=collection_name, points=points_batch)

    # 7. Save manifest
    manifest_path = Path("experiment_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Done! {len(manifest)} chunks {'updated with context' if mode == 'apply' else 'reverted'}.")
    print(f"   Manifest saved to {manifest_path}")
    print(f"\n   Next: run 'python test_retrieval.py' to compare results")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Contextual Retrieval Experiment")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--apply", action="store_true", help="Generate descriptions and re-embed")
    group.add_argument("--revert", action="store_true", help="Restore original embeddings")
    group.add_argument("--dry-run", action="store_true", help="Preview descriptions without upserting")

    parser.add_argument("--content", default="fai_analysis_output/usable_content.json",
                        help="Path to web content JSON")
    parser.add_argument("--pdfs", default="downloaded_pdfs",
                        help="Path to PDF directory")
    parser.add_argument("--ollama-url", default=OLLAMA_DEFAULT_URL,
                        help="Ollama API URL")
    parser.add_argument("--ollama-model", default=OLLAMA_DEFAULT_MODEL,
                        help="Ollama model name")
    parser.add_argument("--collection", default=COLLECTION_NAME,
                        help="Qdrant collection name")

    args = parser.parse_args()

    mode = "apply" if args.apply else ("revert" if args.revert else "dry-run")

    run_experiment(
        mode=mode,
        content_file=Path(args.content),
        pdf_dir=Path(args.pdfs),
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
        collection_name=args.collection,
    )


if __name__ == "__main__":
    main()
