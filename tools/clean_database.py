#!/usr/bin/env python3
"""
Vyčištění a přebudování RAG databáze (Qdrant).
Odstraní záznamy, které obsahují jen názvy souborů bez reálného obsahu.

Použití:
    python clean_database.py --content usable_content.json --output qdrant_database_clean/

Požadavky:
    pip install qdrant-client[fastembed] sentence-transformers tqdm
"""

import argparse
import hashlib
import json
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import re
import sys
import uuid
from pathlib import Path
from collections import Counter

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, FusionQuery, Fusion,
        PointStruct, Prefetch,
        ScalarQuantization, ScalarQuantizationConfig, ScalarType,
        SparseIndexParams, SparseVector,
        SparseVectorParams, VectorParams,
    )
    from fastembed import SparseTextEmbedding
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm
except ImportError as e:
    print(f"❌ Chybí knihovna: {e}")
    print("   Instalace: pip install qdrant-client[fastembed] sentence-transformers tqdm")
    sys.exit(1)


# =============================================================================
# KONFIGURACE
# =============================================================================

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from constants import (
    EMBEDDING_MODEL_NAME as EMBEDDING_MODEL,
    DENSE_VECTOR_SIZE    as DENSE_SIZE,
    SPARSE_MODEL_NAME    as SPARSE_MODEL,
    MIN_CONTENT_LENGTH,
    E5_PASSAGE_PREFIX,
    E5_QUERY_PREFIX,
)


def hash_text(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def stable_uuid(string_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, string_id))


# =============================================================================
# FUNKCE PRO ČIŠTĚNÍ
# =============================================================================

def clean_html(text: str) -> str:
    """Odstraní HTML tagy."""
    if not text:
        return ""
    clean = re.sub(r'<[^>]+>', ' ', text)
    clean = re.sub(r'&[a-zA-Z]+;', ' ', clean)
    clean = re.sub(r'\s+', ' ', clean)
    return clean.strip()


def is_meaningful_content(text: str, title: str = "") -> bool:
    """
    Zkontroluje, jestli text obsahuje smysluplný obsah,
    ne jen opakovaný název souboru.
    """
    if not text:
        return False
    
    cleaned = clean_html(text)
    
    # Příliš krátký
    if len(cleaned) < MIN_CONTENT_LENGTH:
        return False
    
    words = cleaned.lower().split()
    unique_words = set(words)

    # Zkontroluj, jestli to není jen opakovaný název
    if title:
        title_words = set(title.lower().replace('_', ' ').replace('-', ' ').split())
        # Pokud většina unikátních slov je z názvu, je to prázdné
        overlap = unique_words.intersection(title_words)
        non_title_words = unique_words - overlap - {'verze', 'stáhnout', 'naposledy', 'aktualizováno'}
        
        if len(non_title_words) < 10:
            return False
    
    # Zkontroluj opakování
    if len(words) > 0:
        most_common_word = Counter(words).most_common(1)[0]
        # Pokud jedno slovo tvoří víc než 30% textu, je to spam
        if most_common_word[1] / len(words) > 0.3:
            return False
    
    return True


def analyze_content(data: list[dict]) -> dict:
    """Analyzuje obsah a rozdělí na kvalitní a nekvalitní."""
    
    good_records = []
    bad_records = []
    
    stats = {
        'total': len(data),
        'by_type': Counter(),
        'good_by_type': Counter(),
        'bad_reasons': Counter()
    }
    
    for item in data:
        post_type = item.get('post_type', 'unknown')
        stats['by_type'][post_type] += 1
        
        # Spoj všechny části obsahu
        text_parts = []
        for part_type, part_text in item.get('content_parts', []):
            if part_text and part_type != 'title':  # Ignoruj samotný title
                text_parts.append(part_text)
        
        full_text = ' '.join(text_parts)
        title = item.get('title', '')
        
        if is_meaningful_content(full_text, title):
            good_records.append(item)
            stats['good_by_type'][post_type] += 1
        else:
            bad_records.append(item)
            
            # Zjisti důvod
            cleaned = clean_html(full_text)
            if len(cleaned) < MIN_CONTENT_LENGTH:
                stats['bad_reasons']['příliš krátké'] += 1
            elif len(set(cleaned.lower().split())) < MIN_UNIQUE_WORDS:
                stats['bad_reasons']['málo unikátních slov'] += 1
            else:
                stats['bad_reasons']['opakovaný obsah'] += 1
    
    return {
        'good': good_records,
        'bad': bad_records,
        'stats': stats
    }


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Rozdělí text na chunky."""
    text = clean_html(text)
    text = re.sub(r'[^\w\s\.\,\!\?\-\:\;\(\)áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    if not text:
        return []
    
    words = text.split()
    
    if len(words) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start >= len(words) - overlap:
            break
    
    return chunks


def build_clean_database(
    records: list[dict],
    output_dir: Path,
    model_name: str = EMBEDDING_MODEL,
    collection_name: str = "fai_utb_clean"
):
    """Vytvoří vyčištěnou Qdrant databázi s hybrid search vektory."""

    print(f"\n🤖 Načítám dense embedding model...")
    dense_model = SentenceTransformer(model_name)

    print(f"🤖 Načítám sparse model (BM25)...")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    print(f"💾 Vytvářím Qdrant databázi v: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(path=str(output_dir))

    # Smaž existující kolekci a vytvoř novou
    existing = [c.name for c in client.get_collections().collections]
    if collection_name in existing:
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={"dense": VectorParams(size=DENSE_SIZE, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams(index=SparseIndexParams())},
        quantization_config=ScalarQuantization(
            scalar=ScalarQuantizationConfig(
                type=ScalarType.INT8,
                always_ram=True,
            ),
        ),
    )

    # Připrav chunky
    all_chunks = []   # (chunk_id, text, metadata)

    print(f"\n📝 Zpracovávám {len(records)} záznamů...")

    for item in tqdm(records, desc="Chunking"):
        text_parts = []
        for part_type, part_text in item.get('content_parts', []):
            if part_text:
                text_parts.append(part_text)

        full_text = ' '.join(text_parts)
        chunks = chunk_text(full_text)

        for i, chunk in enumerate(chunks):
            chunk_id = f"clean_{item.get('id', 'unknown')}_{i}"
            all_chunks.append((
                chunk_id,
                chunk,
                {
                    'source_id': str(item.get('id', '')),
                    'title': item.get('title', '')[:200],
                    'url': item.get('url', ''),
                    'post_type': item.get('post_type', ''),
                    'chunk_index': i,
                    'total_chunks': len(chunks)
                }
            ))

    print(f"✅ Vytvořeno {len(all_chunks)} chunků")

    # Embedding a uložení po dávkách
    print(f"\n🔢 Generuji embeddingy a ukládám do Qdrant...")

    batch_size = 100
    for i in tqdm(range(0, len(all_chunks), batch_size), desc="Embedding & upsert"):
        batch = all_chunks[i:i + batch_size]
        batch_ids, batch_texts, batch_metas = zip(*batch)

        prefixed_texts = [E5_PASSAGE_PREFIX + t for t in batch_texts]
        dense_embs = dense_model.encode(prefixed_texts, show_progress_bar=False).tolist()
        sparse_embs = list(sparse_model.embed(list(batch_texts)))

        points = []
        for j, (chunk_id, text, meta) in enumerate(batch):
            sp = sparse_embs[j]
            points.append(PointStruct(
                id=stable_uuid(chunk_id),
                vector={
                    "dense": dense_embs[j],
                    "sparse": SparseVector(
                        indices=sp.indices.tolist(),
                        values=sp.values.tolist()
                    )
                },
                payload={
                    **meta,
                    "text": text,
                    "string_id": chunk_id,
                    "content_hash": hash_text(text)
                }
            ))

        client.upsert(collection_name=collection_name, points=points)

    total = client.count(collection_name=collection_name).count
    print(f"\n✅ Databáze vytvořena: {total} dokumentů")

    return client, dense_model, sparse_model


def test_search(client: QdrantClient, dense_model: SentenceTransformer,
                sparse_model: SparseTextEmbedding, collection_name: str,
                queries: list[str]):
    """Otestuje hybrid vyhledávání."""
    print(f"\n🧪 Testovací dotazy (hybrid search):")
    print("-" * 50)

    for query in queries:
        print(f"\n🔍 '{query}'")

        dense_vec = dense_model.encode([E5_QUERY_PREFIX + query]).tolist()[0]
        sparse_vec = list(sparse_model.embed([query]))[0]

        results = client.query_points(
            collection_name=collection_name,
            prefetch=[
                Prefetch(query=dense_vec, using="dense", limit=10),
                Prefetch(
                    query=SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist()
                    ),
                    using="sparse",
                    limit=10
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=3,
            with_payload=True
        )

        for k, point in enumerate(results.points, 1):
            title = point.payload.get('title', 'N/A')[:50]
            text_snippet = point.payload.get('text', '')[:100]
            print(f"   {k}. (score: {point.score:.4f}) {title}")
            print(f"      {text_snippet}...")


def main():
    parser = argparse.ArgumentParser(description='Rebuild clean RAG database (Qdrant)')
    parser.add_argument('--content', type=str,
                        default=os.path.join(_PROJECT_ROOT, 'fai_analysis_output/usable_content.json'),
                        help='Cesta k usable_content.json')
    parser.add_argument('--output', type=str,
                        default=os.path.join(_PROJECT_ROOT, 'qdrant_database_clean'),
                        help='Výstupní složka pro vyčištěnou Qdrant databázi')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("REBUILD CLEAN RAG DATABASE")
    print("=" * 60)
    
    # Načti data
    content_file = Path(args.content)
    if not content_file.exists():
        print(f"❌ Soubor neexistuje: {content_file}")
        sys.exit(1)
    
    print(f"\n📂 Načítám: {content_file}")
    with open(content_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"   Celkem záznamů: {len(data)}")
    
    # Analyzuj a vyčisti
    print(f"\n🔍 Analyzuji kvalitu obsahu...")
    result = analyze_content(data)
    
    stats = result['stats']
    print(f"\n📊 STATISTIKY:")
    print(f"   Celkem záznamů: {stats['total']}")
    print(f"   ✅ Kvalitní: {len(result['good'])}")
    print(f"   ❌ Vyřazené: {len(result['bad'])}")
    
    print(f"\n   Podle typu (celkem → kvalitní):")
    for post_type, total in stats['by_type'].most_common():
        good = stats['good_by_type'].get(post_type, 0)
        print(f"      {post_type}: {total} → {good}")
    
    print(f"\n   Důvody vyřazení:")
    for reason, count in stats['bad_reasons'].most_common():
        print(f"      {reason}: {count}")
    
    if not result['good']:
        print("\n❌ Žádné kvalitní záznamy! Zkontroluj data.")
        sys.exit(1)
    
    # Ulož vyřazené pro kontrolu
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    rejected_file = output_dir / 'rejected_records.json'
    with open(rejected_file, 'w', encoding='utf-8') as f:
        json.dump(result['bad'][:100], f, indent=2, ensure_ascii=False)  # Jen prvních 100
    print(f"\n📝 Ukázka vyřazených záznamů: {rejected_file}")
    
    # Buduj databázi
    client, dense_model, sparse_model = build_clean_database(
        result['good'],
        output_dir
    )

    # Test
    test_queries = [
        "přijímací řízení bakalářské studium",
        "státní závěrečné zkoušky",
        "studijní program informatika",
        "kontakt děkan"
    ]
    test_search(client, dense_model, sparse_model, "fai_utb_clean", test_queries)

    total = client.count(collection_name="fai_utb_clean").count
    print("\n" + "=" * 60)
    print("✅ HOTOVO!")
    print("=" * 60)
    print(f"\nVyčištěná databáze: {args.output}/")
    print(f"Počet dokumentů: {total}")
    print(f"\nPro použití v chatbotu uprav cestu:")
    print(f'   QDRANT_DB_PATH = "{args.output}"')
    print(f'   COLLECTION_NAME = "fai_utb_clean"')


if __name__ == '__main__':
    main()