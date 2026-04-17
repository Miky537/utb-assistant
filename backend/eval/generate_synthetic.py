#!/usr/bin/env python3
"""
Generate synthetic Q&A pairs from Qdrant chunks via Ollama.
Produces questions that test retrieval coverage beyond the 58 hand-written tests.

Unlike paraphrase expansion (which tests robustness of known queries), synthetic
generation discovers blind spots — topics in our data that no existing test covers.

Usage:
    python eval/generate_synthetic.py                    # generate ~300 questions
    python eval/generate_synthetic.py --limit 50         # fewer questions
    python eval/generate_synthetic.py --parallel 5       # 5 concurrent Ollama requests
    python eval/generate_synthetic.py --dry-run          # preview chunks, no LLM calls
    python eval/generate_synthetic.py --chunks 300       # sample fewer source chunks
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests
from qdrant_client import QdrantClient

# Load config without importing heavy models (we only need Qdrant + Ollama)
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"))

from backend.constants import COLLECTION_NAME as _DEF_COLLECTION

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", _DEF_COLLECTION)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://10.5.32.17:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:latest")
OLLAMA_CHAT_URL = OLLAMA_URL.replace("/api/generate", "/api/chat")

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "synthetic_questions.json")

# Chunk categories to sample from (ensures diversity)
CONTENT_KINDS = [
    "web_page",
    "contact_card",
    "contact_group",
    "contact_page",
    "calendar_event",
    "study_program",
    "pdf_table_row",
    "html_table_row",
    "html_table_group",
    "content",
]

# Skip chunks that are too short or too noisy to generate good questions from
MIN_CHUNK_LENGTH = 150

PROMPT_TEMPLATE = """Jsi student Fakulty aplikované informatiky UTB ve Zlíně. Na základě textu níže vymysli {n_questions} otázky, které bys reálně položil chatbotu fakulty, a ke každé napiš stručnou odpověď.

Text:
---
{chunk_text}
---

Pravidla:
- Otázky MUSÍ být konkrétní — obsahovat názvy, data, čísla nebo jména z textu
- Otázky musí být v češtině a končit otazníkem
- Otázky musí být zodpověditelné POUZE z daného textu
- ZAKÁZANÉ typy otázek:
  * Vágní otázky bez kontextu ("Jaký je název programu?", "Kdo vede tým?")
  * Otázky o struktuře textu ("Jak se nazývá kapitola?", "Co je příloha č.3?")
  * Otázky o výzkumu, projektech, publikacích, patentech
  * Otázky o akademickém senátu, vědecké radě, habilitacích
  * Otázky o jazyku výuky bez uvedení konkrétního programu
- POVOLENÉ typy: studijní programy, předměty, přijímací řízení, termíny, stipendia, kontakty, rozvrhy, kredity, poplatky, formuláře, koleje, praxe, Erasmus, SZZ
- Formát: Q: otázka? | A: odpověď
- Bez číslování, bez dalšího textu

Příklad dobrých otázek:
Q: Jaké jsou povinné předměty 2. ročníku Softwarového inženýrství? | A: Databázové systémy, Operační systémy...
Q: Do kdy se podává přihláška na bakalářské studium? | A: Do 31. března.

Vygeneruj přesně {n_questions} řádků."""

# Words that indicate a bad synthetic question (too vague, research, meta)
BAD_QUESTION_PATTERNS = [
    "jak se nazývá kapitola", "co je příloha", "v jakém jazyce je výuka",
    "v jakém jazyce jsou vyučovány", "která fakulta je zodpovědná",
    "kdo je profesorem", "kdo vede tým", "kdo je ph.d",
    "jaký název má program", "jaký je název předmětu",
    "co se týká robotických", "jak se označení kategorií",
    "kdo je konzultantem pro projekt", "kdo je hlavní supervisor",
    "kdo zahájil a vedl jednání", "kolik členů bylo přítomno",
    "které země jsou zmíněny", "kdo je autorem aplikace",
    "jak dlouho trvá řešení projektu", "který projekt byl realizován",
    "co se stalo s zásilkou", "jak se jmenuje přítomný",
    "dizertační práci", "habilitační", "vědecké rady",
    "akademického senátu",
]


def fetch_chunks(qdrant_url: str, collection: str, max_chunks: int = 500) -> list[dict]:
    """Scroll through Qdrant and collect diverse chunks."""
    client = QdrantClient(url=qdrant_url)
    total = client.count(collection_name=collection).count
    print(f"Total chunks in Qdrant: {total}")

    all_chunks = []
    next_offset = None

    while True:
        result = client.scroll(
            collection_name=collection,
            limit=100,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        points, next_offset = result
        for point in points:
            payload = point.payload or {}
            text = payload.get("text", "")
            if len(text) < MIN_CHUNK_LENGTH:
                continue
            all_chunks.append({
                "id": str(point.id),
                "text": text,
                "source": payload.get("source", ""),
                "title": payload.get("title", ""),
                "content_kind": payload.get("content_kind", "content"),
                "document_kind": payload.get("document_kind", "document"),
                "url": payload.get("url", ""),
            })
        if next_offset is None:
            break

    print(f"Eligible chunks (>= {MIN_CHUNK_LENGTH} chars): {len(all_chunks)}")
    return all_chunks


def sample_diverse_chunks(chunks: list[dict], target: int) -> list[dict]:
    """Sample chunks with category diversity — don't oversample any one content_kind."""
    by_kind: dict[str, list[dict]] = {}
    for chunk in chunks:
        kind = chunk["content_kind"]
        by_kind.setdefault(kind, []).append(chunk)

    # Shuffle within each category
    for kind in by_kind:
        random.shuffle(by_kind[kind])

    print(f"\nChunk distribution:")
    for kind in sorted(by_kind, key=lambda k: -len(by_kind[k])):
        print(f"  {kind:<25} {len(by_kind[kind]):>5}")

    # Round-robin sample across categories
    sampled = []
    category_iters = {k: iter(v) for k, v in by_kind.items()}
    while len(sampled) < target and category_iters:
        exhausted = []
        for kind in list(category_iters.keys()):
            if len(sampled) >= target:
                break
            try:
                sampled.append(next(category_iters[kind]))
            except StopIteration:
                exhausted.append(kind)
        for kind in exhausted:
            del category_iters[kind]

    random.shuffle(sampled)
    return sampled


def _is_bad_question(question: str) -> bool:
    """Check if a generated question matches known bad patterns."""
    q_lower = question.lower()
    if "?" not in question:
        return True  # statements, not questions
    for pattern in BAD_QUESTION_PATTERNS:
        if pattern in q_lower:
            return True
    return False


def _is_duplicate(question: str, existing: set[str], threshold: float = 0.7) -> bool:
    """Simple word-overlap deduplication."""
    q_words = set(question.lower().split())
    for existing_q in existing:
        e_words = set(existing_q.lower().split())
        if not q_words or not e_words:
            continue
        overlap = len(q_words & e_words) / min(len(q_words), len(e_words))
        if overlap >= threshold:
            return True
    return False


def generate_qa_from_chunk(chunk: dict, dry_run: bool = False) -> list[dict]:
    """Call Ollama to generate Q&A pairs from a single chunk."""
    text = chunk["text"]
    # More questions for richer chunks
    n_questions = 3 if len(text) > 800 else 2 if len(text) > 400 else 1

    prompt = PROMPT_TEMPLATE.format(chunk_text=text[:3000], n_questions=n_questions)

    if dry_run:
        return [{"question": f"[placeholder Q{i+1}]", "answer": f"[placeholder A{i+1}]"}
                for i in range(n_questions)]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.5, "num_predict": 400},
    }

    try:
        resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=60)
        resp.raise_for_status()
        text_resp = resp.json()["message"]["content"].strip()
    except Exception as e:
        print(f"  ERROR: {e}")
        return []

    # Parse "Q: ... | A: ..." lines
    pairs = []
    for line in text_resp.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip leading numbering
        for prefix in ("1.", "2.", "3.", "1)", "2)", "3)", "- ", "* "):
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break

        if "Q:" in line and "A:" in line:
            parts = line.split("A:", 1)
            q = parts[0].replace("Q:", "").strip().rstrip("|").strip()
            a = parts[1].strip()
            if q and a:
                pairs.append({"question": q, "answer": a})
        elif line.startswith("Q:"):
            q = line.replace("Q:", "").strip()
            if q:
                pairs.append({"question": q, "answer": ""})

    return pairs


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Q&A from Qdrant chunks")
    parser.add_argument("--chunks", type=int, default=500,
                        help="Max source chunks to sample from Qdrant (default: 500)")
    parser.add_argument("--limit", type=int, default=300,
                        help="Target number of questions to generate (default: 300)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview chunk selection without calling LLM")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Number of parallel Ollama requests (default: 1, try 3-5)")
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"Fetching chunks from Qdrant ({QDRANT_URL})...")
    all_chunks = fetch_chunks(QDRANT_URL, COLLECTION_NAME, max_chunks=args.chunks)

    # Estimate: ~1.5 questions per chunk after filtering
    n_chunks_needed = min(len(all_chunks), int(args.limit / 1.5) + 20)
    sampled = sample_diverse_chunks(all_chunks, n_chunks_needed)
    print(f"\nSampled {len(sampled)} chunks (targeting ~{args.limit} questions)")

    results = []
    total_questions = 0
    seen_questions: set[str] = set()
    filtered_bad = 0
    filtered_dup = 0

    def _process_chunk(chunk_idx: int, chunk: dict) -> tuple[int, list[dict]]:
        """Generate Q&A for one chunk (runs in thread)."""
        pairs = generate_qa_from_chunk(chunk, dry_run=args.dry_run)
        return chunk_idx, pairs

    def _collect_pairs(chunk: dict, pairs: list[dict]) -> None:
        """Filter and collect pairs (runs in main thread for thread safety)."""
        nonlocal total_questions, filtered_bad, filtered_dup
        for pair in pairs:
            if total_questions >= args.limit:
                break
            if not args.dry_run and _is_bad_question(pair["question"]):
                print(f"  [FILTERED] {pair['question'][:60]}")
                filtered_bad += 1
                continue
            if not args.dry_run and _is_duplicate(pair["question"], seen_questions):
                print(f"  [DEDUP] {pair['question'][:60]}")
                filtered_dup += 1
                continue
            q_hash = hashlib.md5(pair["question"].encode()).hexdigest()[:8]
            entry = {
                "id": f"syn_{q_hash}",
                "question": pair["question"],
                "expected_answer": pair["answer"],
                "source_chunk_id": chunk["id"],
                "source_url": chunk["url"],
                "source_title": chunk["title"],
                "content_kind": chunk["content_kind"],
            }
            results.append(entry)
            seen_questions.add(pair["question"])
            total_questions += 1
            print(f"  Q: {pair['question'][:70]}")

    n_workers = max(1, args.parallel)
    if n_workers == 1:
        # Sequential mode (original behavior)
        for i, chunk in enumerate(sampled):
            if total_questions >= args.limit:
                break
            print(f"\n[{i+1}/{len(sampled)}] {chunk['content_kind']}: {chunk['title'][:50]}")
            pairs = generate_qa_from_chunk(chunk, dry_run=args.dry_run)
            _collect_pairs(chunk, pairs)
            if not args.dry_run and i < len(sampled) - 1:
                time.sleep(0.3)
    else:
        # Parallel mode — submit batches to thread pool
        print(f"\nUsing {n_workers} parallel workers")
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            batch_start = 0
            while batch_start < len(sampled) and total_questions < args.limit:
                batch_end = min(batch_start + n_workers, len(sampled))
                batch = list(enumerate(sampled[batch_start:batch_end], start=batch_start))

                futures = {
                    pool.submit(_process_chunk, idx, chunk): (idx, chunk)
                    for idx, chunk in batch
                }

                # Collect in submission order for deterministic output
                for future in as_completed(futures):
                    idx, chunk = futures[future]
                    print(f"\n[{idx+1}/{len(sampled)}] {chunk['content_kind']}: {chunk['title'][:50]}")
                    try:
                        _, pairs = future.result()
                        _collect_pairs(chunk, pairs)
                    except Exception as e:
                        print(f"  ERROR: {e}")

                batch_start = batch_end

    # Save
    if not args.dry_run:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n{'='*70}")
        print(f"Saved {len(results)} synthetic questions to {OUTPUT_FILE}")
        print(f"Filtered: {filtered_bad} bad, {filtered_dup} duplicates")

        # Stats
        by_kind: dict[str, int] = {}
        for r in results:
            by_kind[r["content_kind"]] = by_kind.get(r["content_kind"], 0) + 1
        print(f"\nQuestions by source type:")
        for kind in sorted(by_kind, key=lambda k: -by_kind[k]):
            print(f"  {kind:<25} {by_kind[kind]:>4}")
    else:
        print(f"\n[DRY RUN] Would generate ~{len(results)} questions from {len(sampled)} chunks")


if __name__ == "__main__":
    main()
