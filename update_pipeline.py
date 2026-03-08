#!/usr/bin/env python3
"""
Qdrant RAG pipeline pro FAI UTB s inkrementálními aktualizacemi.

Při každém novém ES exportu zpracuje POUZE změněné dokumenty.
Hybrid search: dense vektory (MPNET) + sparse vektory (BM25).

Použití:
    python update_pipeline.py                        # inkrementální update
    python update_pipeline.py --reset                # přebuduj celou DB
    python update_pipeline.py --content novy.json    # jiný zdrojový soubor

Požadavky:
    pip install qdrant-client[fastembed] sentence-transformers tqdm pdfplumber
"""

import argparse
import hashlib
import json
import re
import sys
import uuid
from collections import Counter
from pathlib import Path

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, FusionQuery, Fusion,
        PointIdsList, PointStruct,
        Prefetch, SparseIndexParams,
        SparseVector, SparseVectorParams,
        VectorParams,
    )
except ImportError:
    print("❌ qdrant-client není nainstalován!")
    print("   pip install qdrant-client[fastembed]")
    sys.exit(1)

try:
    from fastembed import SparseTextEmbedding
except ImportError:
    print("❌ fastembed není nainstalován!")
    print("   pip install qdrant-client[fastembed]")
    sys.exit(1)

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("❌ sentence-transformers není nainstalován!")
    sys.exit(1)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False
    print("⚠️  pdfplumber není nainstalován, PDF nebudou zpracována")
    print("   pip install pdfplumber")


# =============================================================================
# KONFIGURACE
# =============================================================================

QDRANT_DB_PATH = "qdrant_database"
COLLECTION_NAME = "fai_utb"
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
DENSE_SIZE = 768
SPARSE_MODEL = "Qdrant/bm25"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 20
BATCH_SIZE = 100

MIN_CONTENT_LENGTH = 100


# =============================================================================
# POMOCNÉ FUNKCE
# =============================================================================

def hash_text(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def stable_uuid(string_id: str) -> str:
    """Deterministické UUID z řetězcového ID — stabilní přes všechny běhy."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, string_id))


# =============================================================================
# ČIŠTĚNÍ TEXTU
# =============================================================================

def clean_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'&[a-zA-Z]+;', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def clean_text(text: str) -> str:
    text = clean_html(text)
    text = re.sub(r'[^\w\s\.\,\!\?\-\:\;\(\)\@\+áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# =============================================================================
# KONTROLA KVALITY OBSAHU
# =============================================================================

def is_meaningful(text: str, title: str = "") -> bool:
    """Vrátí True pokud text obsahuje smysluplný obsah (ne jen spam nebo prázdná data)."""
    cleaned = clean_html(text)

    if len(cleaned) < MIN_CONTENT_LENGTH:
        return False

    words = cleaned.lower().split()
    unique_words = set(words)

    if title:
        title_words = set(title.lower().replace('_', ' ').replace('-', ' ').split())
        non_title = unique_words - unique_words.intersection(title_words) - {
            'verze', 'stáhnout', 'naposledy', 'aktualizováno'
        }
        if len(non_title) < 5:
            return False

    if words:
        most_common_count = Counter(words).most_common(1)[0][1]
        if most_common_count / len(words) > 0.3:
            return False

    return True


# =============================================================================
# CONTACT CARD PARSING
# =============================================================================

def parse_contact_cards(text: str) -> list[str]:
    """
    Parse a contact list page into per-person contact cards.
    Each card contains one person's role, name, and contact details.
    Returns list of card strings, or [] if this doesn't look like a contact page.
    """
    if text.count('Telefon:') < 2:
        return []

    # Match kancelář entries like "U51/806", "U51 806", "U5 A518"
    kancelar_re = re.compile(r'Kancelář:\s*[A-Z]\d+[/\s][\w]+')
    parts = kancelar_re.split(text)
    kancelars = kancelar_re.findall(text)

    if len(kancelars) < 2:
        return []

    ACADEMIC_TITLES = ('Ing.', 'doc.', 'prof.', 'Mgr.', 'RNDr.', 'PhDr.', 'Bc.',
                       'JUDr.', 'MVDr.', 'MUDr.', 'DiS.')
    SECTION_HEADERS = re.compile(
        r'^(?:Interní pracovníci\s+|Externí pracovníci\s+|Profesoři\s+|'
        r'Docenti\s+|Odborní asistenti\s+|Asistenti\s+|Lektoři\s+|'
        r'Výzkumní\s+pracovníci\s+|Vedoucí\s+pracovníci\s+)+'
    )

    cards = []
    for i, seg in enumerate(parts):
        seg = seg.strip()
        if not seg:
            continue

        card_text = (seg + ' ' + kancelars[i]) if i < len(kancelars) else seg

        if 'Telefon:' not in card_text:
            continue
        if not any(t in card_text for t in ACADEMIC_TITLES):
            continue

        # Strip section headers from start
        card_text = SECTION_HEADERS.sub('', card_text.strip())

        if card_text.strip():
            cards.append(card_text.strip())

    return cards


# =============================================================================
# CHUNKING
# =============================================================================

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = clean_text(text)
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


# =============================================================================
# NAČÍTÁNÍ DOKUMENTŮ
# =============================================================================

def load_web_content(content_file: Path) -> list[dict]:
    if not content_file.exists():
        print(f"⚠️  Soubor {content_file} neexistuje")
        return []

    with open(content_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"📄 Načteno {len(data)} záznamů z webu")

    documents = []
    for item in data:
        text_parts = []
        for part_type, part_text in item.get('content_parts', []):
            if part_text and part_type != 'title':
                text_parts.append(part_text)

        full_text = ' '.join(text_parts)
        title = item.get('title', '')

        if not is_meaningful(full_text, title):
            continue

        documents.append({
            'id': f"web_{item.get('id', 'unknown')}",
            'source': item.get('url', 'unknown'),
            'source_type': 'web',
            'title': title,
            'text': full_text,
            'url': item.get('url', ''),
            'language': item.get('language', 'cs')
        })

    print(f"✅ {len(documents)} kvalitních webových dokumentů")
    return documents


def load_pdfs(pdf_dir: Path) -> list[dict]:
    if not HAS_PDFPLUMBER:
        return []

    if not pdf_dir.exists():
        print(f"⚠️  Složka {pdf_dir} neexistuje")
        return []

    pdf_files = list(pdf_dir.glob('*.pdf'))
    print(f"📄 Nalezeno {len(pdf_files)} PDF souborů")

    documents = []
    iterator = tqdm(pdf_files, desc="Extrakce PDF") if HAS_TQDM else pdf_files

    for pdf_path in iterator:
        try:
            text_parts = []
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            text = '\n'.join(text_parts)
        except Exception as e:
            print(f"  ⚠️  Chyba {pdf_path.name}: {e}")
            continue

        if text and len(text) > 100:
            documents.append({
                'id': f"pdf_{pdf_path.stem}",
                'source': pdf_path.name,
                'source_type': 'pdf',
                'title': pdf_path.stem.replace('_', ' ').replace('-', ' '),
                'text': text,
                'url': '',
                'language': 'cs'
            })

    print(f"✅ {len(documents)} PDF dokumentů")
    return documents


# =============================================================================
# QDRANT — SPRÁVA KOLEKCE
# =============================================================================

def get_or_create_collection(client: QdrantClient, collection_name: str):
    existing = [c.name for c in client.get_collections().collections]

    if collection_name not in existing:
        print(f"🆕 Vytvářím novou kolekci: {collection_name}")
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(size=DENSE_SIZE, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=SparseIndexParams())
            }
        )
    else:
        print(f"✅ Připojeno ke kolekci: {collection_name}")


def get_existing_hashes(client: QdrantClient, collection_name: str) -> dict[str, str]:
    """Vrátí {string_id: content_hash} pro všechny body v kolekci."""
    hashes = {}
    offset = None

    while True:
        results, offset = client.scroll(
            collection_name=collection_name,
            with_payload=["string_id", "content_hash"],
            with_vectors=False,
            limit=1000,
            offset=offset
        )
        for point in results:
            sid = point.payload.get("string_id")
            chash = point.payload.get("content_hash")
            if sid and chash:
                hashes[sid] = chash

        if offset is None:
            break

    return hashes


# =============================================================================
# EMBEDDING A UKLÁDÁNÍ
# =============================================================================

def process_documents(
    documents: list[dict],
    dense_model: SentenceTransformer,
    sparse_model: SparseTextEmbedding,
    client: QdrantClient,
    collection_name: str,
    existing_hashes: dict[str, str]
) -> tuple[int, int, int, set[str]]:
    """
    Inkrementálně zpracuje dokumenty — embeduje a uloží pouze změněné.

    Vrátí (přidáno, aktualizováno, přeskočeno, všechna_aktuální_ids).
    """
    # Fáze 1: chunking všech dokumentů (bez embeddingů)
    all_chunks = []   # (chunk_id, text, metadata, content_hash)
    all_chunk_ids = set()

    iterator = tqdm(documents, desc="Chunking") if HAS_TQDM else documents
    for doc in iterator:
        full_text = (doc['title'] + '\n\n' + doc['text']) if doc['title'] else doc['text']

        # Use per-person contact card chunking for contact list pages
        contact_cards = parse_contact_cards(doc['text'])
        if contact_cards:
            titled_cards = [(f"card_{j}", clean_text(doc['title'] + ' ' + card))
                            for j, card in enumerate(contact_cards)]
            raw_chunks = [(cid, txt) for cid, txt in titled_cards if txt]
        else:
            raw_chunks = [(f"chunk_{i}", chunk) for i, chunk in enumerate(chunk_text(full_text))]

        for chunk_suffix, chunk in raw_chunks:
            chunk_id = f"{doc['id']}_{chunk_suffix}"
            all_chunk_ids.add(chunk_id)
            all_chunks.append((
                chunk_id,
                chunk,
                {
                    'source': doc['source'],
                    'source_type': doc['source_type'],
                    'title': doc['title'][:200],
                    'url': doc.get('url', ''),
                    'chunk_index': len(all_chunks),
                    'total_chunks': len(raw_chunks),
                    'language': doc.get('language', 'cs')
                },
                hash_text(chunk)
            ))

    print(f"   Celkem chunků: {len(all_chunks)}")

    # Fáze 2: filtruj pouze změněné/nové
    to_upsert = [
        (cid, txt, meta, h) for cid, txt, meta, h in all_chunks
        if existing_hashes.get(cid) != h
    ]
    skipped = len(all_chunks) - len(to_upsert)
    print(f"   K upsertování: {len(to_upsert)} | Přeskočeno (cache): {skipped}")

    if not to_upsert:
        return 0, 0, skipped, all_chunk_ids

    # Fáze 3: embedding a uložení po dávkách
    added = 0
    updated = 0

    batch_range = range(0, len(to_upsert), BATCH_SIZE)
    if HAS_TQDM:
        batch_range = tqdm(list(batch_range), desc="Embedding & upsert")

    for i in batch_range:
        batch = to_upsert[i:i + BATCH_SIZE]
        batch_ids, batch_texts, batch_metas, batch_hashes = zip(*batch)

        dense_embs = dense_model.encode(list(batch_texts), show_progress_bar=False).tolist()
        sparse_embs = list(sparse_model.embed(list(batch_texts)))

        points = []
        for j, (chunk_id, text, meta, content_hash) in enumerate(batch):
            if chunk_id in existing_hashes:
                updated += 1
            else:
                added += 1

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
                    "content_hash": content_hash
                }
            ))

        client.upsert(collection_name=collection_name, points=points)

    return added, updated, skipped, all_chunk_ids


def delete_removed_chunks(
    client: QdrantClient,
    collection_name: str,
    existing_hashes: dict[str, str],
    current_chunk_ids: set[str]
) -> int:
    """Smaže chunky dokumentů, které již nejsou v aktuálním exportu."""
    to_delete = [
        stable_uuid(sid)
        for sid in existing_hashes
        if sid not in current_chunk_ids
    ]

    if not to_delete:
        return 0

    for i in range(0, len(to_delete), 1000):
        client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=to_delete[i:i + 1000])
        )

    return len(to_delete)


# =============================================================================
# TEST VYHLEDÁVÁNÍ
# =============================================================================

def test_search(
    client: QdrantClient,
    dense_model: SentenceTransformer,
    sparse_model: SparseTextEmbedding,
    collection_name: str
):
    queries = [
        "přijímací řízení bakalářské studium",
        "státní závěrečné zkoušky",
        "kontakt děkan"
    ]

    print("\n🧪 Testovací dotazy (hybrid search):")
    print("-" * 50)

    for query in queries:
        print(f"\n🔍 '{query}'")
        dense_vec = dense_model.encode([query]).tolist()[0]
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


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Qdrant RAG pipeline pro FAI UTB (inkrementální aktualizace)'
    )
    parser.add_argument('--content', default='fai_analysis_output/usable_content.json',
                        help='Cesta k usable_content.json (ES export)')
    parser.add_argument('--pdfs', default='downloaded_pdfs',
                        help='Složka s PDF soubory')
    parser.add_argument('--output', default=QDRANT_DB_PATH,
                        help='Cesta k Qdrant databázi')
    parser.add_argument('--collection', default=COLLECTION_NAME,
                        help='Název kolekce')
    parser.add_argument('--reset', action='store_true',
                        help='Smaž celou databázi a přebuduj od začátku')
    args = parser.parse_args()

    print("=" * 60)
    print("QDRANT RAG PIPELINE — FAI UTB")
    print("=" * 60)

    # Inicializace modelů
    print("\n🤖 Načítám dense embedding model...")
    dense_model = SentenceTransformer(DENSE_MODEL)

    print("🤖 Načítám sparse model (BM25)...")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    # Připojení k Qdrant
    print(f"\n💾 Připojuji se k Qdrant: {args.output}")
    client = QdrantClient(path=args.output)

    if args.reset:
        print("⚠️  Reset: mažu existující kolekci...")
        try:
            client.delete_collection(args.collection)
        except Exception:
            pass

    get_or_create_collection(client, args.collection)

    # Načti existující hashe (pro inkrementální porovnání)
    print("\n🔍 Načítám existující hashe z databáze...")
    existing_hashes = get_existing_hashes(client, args.collection)
    print(f"   Existující chunků v DB: {len(existing_hashes)}")

    # Načti dokumenty z nového exportu
    print("\n📥 Načítám dokumenty...")
    all_documents = []
    all_documents.extend(load_web_content(Path(args.content)))
    all_documents.extend(load_pdfs(Path(args.pdfs)))

    if not all_documents:
        print("❌ Žádné dokumenty k zpracování!")
        sys.exit(1)

    print(f"\n📊 Celkem kvalitních dokumentů: {len(all_documents)}")

    # Inkrementální zpracování
    print("\n🔢 Zpracovávám dokumenty...")
    added, updated, skipped, current_ids = process_documents(
        all_documents, dense_model, sparse_model,
        client, args.collection, existing_hashes
    )

    # Smaž dokumenty, které zmizely z exportu
    deleted = delete_removed_chunks(client, args.collection, existing_hashes, current_ids)

    # Souhrn
    total = client.count(collection_name=args.collection).count
    print("\n" + "=" * 60)
    print("✅ HOTOVO!")
    print("=" * 60)
    print(f"   Přidáno:       {added}")
    print(f"   Aktualizováno: {updated}")
    print(f"   Přeskočeno:    {skipped}  (beze změny — cache)")
    print(f"   Smazáno:       {deleted}")
    print(f"   Celkem v DB:   {total}")

    test_search(client, dense_model, sparse_model, args.collection)


if __name__ == '__main__':
    main()
