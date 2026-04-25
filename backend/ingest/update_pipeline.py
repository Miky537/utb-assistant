#!/usr/bin/env python3
"""
Qdrant RAG pipeline pro FAI UTB s inkrementálními aktualizacemi.

Při každém novém ES exportu zpracuje POUZE změněné dokumenty.
Hybrid search: dense vektory (BGE-M3 via remote API) + sparse vektory (BM25).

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
import os
import sys
import uuid

# Fix Windows console encoding for emoji/Unicode output
if sys.platform == "win32" and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

# Ensure repo root on sys.path so "from backend.X import Y" resolves when run directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

from backend._env import load_env
load_env()

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, FusionQuery, Fusion,
        PointIdsList, PointStruct,
        Prefetch, ScalarQuantization, ScalarQuantizationConfig, ScalarType,
        SparseIndexParams,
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
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# Suppress noisy pdfminer color-space warnings (non-fatal rendering artefacts)
import logging
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# --- Extracted modules ---
from backend.ingest.text_utils import (
    clean_text, is_meaningful,
    _normalize_tags, _is_document_wrapper,
    _extract_academic_year, _academic_year_start, _extract_program_name,
    _page_category, _is_archive_page, _is_low_priority_page,
    lemmatize_text,
)
from backend.ingest.pdf_extraction import load_pdfs
from backend.ingest.chunking import _build_document_chunks, _chunk_metadata, prepend_context

# Contextual descriptions file (output of contextual_index.py --generate).
# Loaded lazily in main() and passed to process_documents() for prepend.
CONTEXTUAL_DESCRIPTIONS_FILE = Path(__file__).parent / "contextual_descriptions.json"


def _load_contextual_descriptions() -> dict[str, str]:
    if not CONTEXTUAL_DESCRIPTIONS_FILE.exists():
        return {}
    try:
        with open(CONTEXTUAL_DESCRIPTIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data:
            print(f"📝 Načteno {len(data)} kontextuálních popisů z {CONTEXTUAL_DESCRIPTIONS_FILE.name}")
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"⚠  Nepodařilo se načíst {CONTEXTUAL_DESCRIPTIONS_FILE.name}: {e}")
        return {}


# =============================================================================
# KONFIGURACE
# =============================================================================

from backend.constants import (
    COLLECTION_NAME,
    DENSE_VECTOR_SIZE    as DENSE_SIZE,
    SPARSE_MODEL_NAME    as SPARSE_MODEL,
    INDEXING_BATCH_SIZE   as BATCH_SIZE,
    CHUNK_SCHEMA_VERSION,
)

INDEXABLE_WEB_POST_TYPES = {
    "page",
    "post",
    "contacts",
    "mdocs-posts",
}


# =============================================================================
# POMOCNÉ FUNKCE
# =============================================================================

# MD5 hash of text content (for change detection)
def hash_text(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


# MD5 hash of a JSON-serializable value
def hash_payload(value) -> str:
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(serialized.encode('utf-8')).hexdigest()


# Deterministic UUID from a string ID (stable across runs)
def stable_uuid(string_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, string_id))


# =============================================================================
# NAČÍTÁNÍ WEBOVÉHO OBSAHU
# =============================================================================

# Load web content from JSON export and build document dicts
def load_web_content(content_file: Path) -> list[dict]:
    if not content_file.exists():
        print(f"⚠️  Soubor {content_file} neexistuje")
        return []

    with open(content_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"📄 Načteno {len(data)} záznamů z webu")

    documents = []
    for item in data:
        post_type = item.get('post_type', '')
        if post_type not in INDEXABLE_WEB_POST_TYPES:
            continue

        text_parts = []
        for part_type, part_text in item.get('content_parts', []):
            if part_text and part_type != 'title':
                text_parts.append(part_text)

        full_text = '\n\n'.join(text_parts)
        title = item.get('title', '')
        pdf_urls = item.get('pdf_urls', [])

        if _is_document_wrapper(post_type, full_text, pdf_urls):
            continue

        if not is_meaningful(full_text, title):
            continue

        tags = _normalize_tags(item.get('tags', []))
        academic_year = _extract_academic_year(title, full_text)
        url = item.get('url', '')
        html_tables = item.get('html_tables', [])
        html_headings = item.get('html_headings', [])
        page_cat = _page_category(url)
        doc = {
            'id': f"web_{item.get('id', 'unknown')}",
            'source': url or 'unknown',
            'source_type': 'web',
            'document_kind': 'contact_page' if post_type == 'contacts' else 'web_page',
            'title': title,
            'text': full_text,
            'url': url,
            'language': item.get('language', 'cs'),
            'post_type': post_type,
            'published_at': item.get('date', ''),
            'modified_at':  item.get('modified_at', ''),
            'tags': tags,
            'tag_text': ', '.join(tags),
            'academic_year': academic_year,
            'academic_year_start': _academic_year_start(academic_year),
            'program': _extract_program_name(title, full_text),
            'page_category': page_cat,
            'is_news': page_cat == 'news' or post_type == 'post',
            'is_archive': _is_archive_page(url, title),
            'is_low_priority': _is_low_priority_page(url, title, page_cat),
        }
        if html_tables:
            doc['tables'] = html_tables
            doc['narrative_text'] = full_text   # non-table text -> narrative chunks
        # Store section-level splits when available (from jsonStatistics.py)
        content_sections = item.get('content_sections')
        if content_sections and len(content_sections) > 1:
            doc['content_sections'] = content_sections
        elif html_headings:
            # Fallback: store first heading for docs without section splits
            doc['section_heading'] = html_headings[0][:120]
        documents.append(doc)

    print(f"✅ {len(documents)} kvalitních webových dokumentů")
    return documents


# =============================================================================
# SYNTETICKÉ CHUNKY
# =============================================================================

# Ručně vytvořené chunky, které popisují samotného chatbota. Retrieval je najde
# na meta-dotazy typu "Co umíš?" / "S čím mi pomůžeš?" čistě přes sémantickou
# podobnost (BGE-M3) — bez runtime heuristiky v search.py.
# Body — the LLM paraphrases this back to the user. Kept conversational
# and grounded (no "Jsem chatbot. Jsem AI asistent." laundry list that
# the LLM would otherwise quote verbatim).
_SYNTHETIC_ABOUT_CHATBOT_TEXT = (
    "S čím ti mohu pomoct? Jsem AI asistent Fakulty aplikované informatiky "
    "(FAI) Univerzity Tomáše Bati ve Zlíně. Odpovídám výhradně na otázky "
    "spojené s webem FAI UTB. Mohu ti pomoct například s: podmínkami přijetí "
    "ke studiu, studijními programy a jejich předměty, úředními hodinami "
    "studijního oddělení, kontakty na vyučující a zaměstnance fakulty, "
    "harmonogramem akademického roku, stipendii a poplatky, informacemi o "
    "Erasmu a zahraničních pobytech. Nedokážu odpovídat na otázky "
    "nesouvisející s FAI UTB, jako je počasí, sport nebo politika. Moje "
    "odpovědi vycházejí z veřejně dostupných informací na webu fai.utb.cz."
)


# Retrieval-only keyword line. Inserted as a "Klíčová témata:" metadata
# prefix — same shape as the Typ:/Název:/Cesta: lines that
# _build_chunk_prefix adds to regular web pages. BGE-M3 weights leading
# tokens heavily, so this pulls the chunk to rank #1 on short meta-queries
# ("Kdo jsi?", "Co umíš?") without polluting the user-visible answer —
# the LLM treats metadata prefixes as context and paraphrases the body
# below instead of parroting the keyword line.
_SYNTHETIC_ABOUT_CHATBOT_KEYWORDS = (
    "kdo jsem, kdo jsi, co umím, co umíš, k čemu jsem, k čemu sloužím, "
    "s čím ti mohu pomoct, s čím mi pomůžeš, jaké mám schopnosti, "
    "jaké jsou tvé schopnosti, co dělá tento chatbot, jak funguje AI asistent"
)


def build_synthetic_chunks() -> list[dict]:
    title = "AI asistent FAI UTB — o chatbotovi"
    body = (
        f"Typ: Stálá informace\n"
        f"Název: {title}\n"
        f"Klíčová témata: {_SYNTHETIC_ABOUT_CHATBOT_KEYWORDS}\n\n"
        f"{_SYNTHETIC_ABOUT_CHATBOT_TEXT}"
    )
    return [{
        'id': 'synthetic_about_chatbot',
        'title': title,
        'text': body,
        'source': 'synthetic',
        'source_type': 'web',
        'document_kind': 'web_page',
        'url': '',
        'language': 'cs',
        'post_type': 'page',
        '_prebuilt_chunk': True,
    }]


# =============================================================================
# QDRANT — SPRÁVA KOLEKCE
# =============================================================================

# Create the Qdrant collection if it doesn't exist yet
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
                "sparse":          SparseVectorParams(index=SparseIndexParams()),
                "sparse_lemma":    SparseVectorParams(index=SparseIndexParams()),
                # TF-injection BM25F variant: sparse encoding of a per-chunk
                # text where title / section heading / URL breadcrumb / parent
                # slug are repeated, inflating BM25 TF on those high-authority
                # fields. See `chunking._build_weighted_text` for the layout.
                "sparse_weighted": SparseVectorParams(index=SparseIndexParams()),
            },
            quantization_config=ScalarQuantization(
                scalar=ScalarQuantizationConfig(
                    type=ScalarType.INT8,
                    always_ram=True,
                ),
            ),
        )
    else:
        print(f"✅ Připojeno ke kolekci: {collection_name}")


# Get all existing {string_id: content_hash} pairs from the collection
def get_existing_hashes(client: QdrantClient, collection_name: str) -> dict[str, str]:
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

# Chunk documents, embed them, and upsert only changed ones into Qdrant
def process_documents(
    documents: list[dict],
    dense_model,
    sparse_model: SparseTextEmbedding,
    client: QdrantClient,
    collection_name: str,
    existing_hashes: dict[str, str],
    contextual_descriptions: dict[str, str] | None = None,
) -> tuple[int, int, int, set[str]]:
    all_chunks = []
    all_chunk_ids = set()
    ctx_applied = 0
    ctx_map = contextual_descriptions or {}

    iterator = tqdm(documents, desc="Chunking") if HAS_TQDM else documents
    for doc in iterator:
        raw_chunks = _build_document_chunks(doc)
        total_chunks = len(raw_chunks)

        for local_index, chunk_info in enumerate(raw_chunks):
            chunk_text_value = chunk_info['text']
            if not chunk_text_value:
                continue

            chunk_id = f"{doc['id']}_{chunk_info['suffix']}"

            # Prepend LLM-generated context description if available.
            # Done BEFORE hash so change detection picks up ctx updates automatically.
            if ctx_map:
                _desc = ctx_map.get(chunk_id)
                if _desc:
                    chunk_text_value = prepend_context(chunk_text_value, _desc)
                    ctx_applied += 1

            # Field-weighted text for the sparse_weighted vector. Falls back
            # to the regular text when chunking didn't compute one (legacy
            # path or branches the future may add) so indexing stays robust.
            weighted_text_value = chunk_info.get('text_weighted') or chunk_text_value

            meta = _chunk_metadata(doc, local_index, total_chunks, chunk_info.get('meta', {}))
            content_hash = hash_payload({
                'schema': CHUNK_SCHEMA_VERSION,
                'text': chunk_text_value,
                'text_weighted': weighted_text_value,
                'meta': meta,
            })

            all_chunk_ids.add(chunk_id)
            all_chunks.append((chunk_id, chunk_text_value, weighted_text_value, meta, content_hash))

    web_chunks = sum(1 for cid, *_ in all_chunks if cid.startswith('web_'))
    pdf_chunks = sum(1 for cid, *_ in all_chunks if cid.startswith('pdf_'))
    prog_chunks = sum(1 for cid, *_ in all_chunks if cid.startswith('program_'))
    other_chunks = len(all_chunks) - web_chunks - pdf_chunks - prog_chunks
    print(f"   Celkem chunků: {len(all_chunks)} "
          f"(web={web_chunks}, pdf={pdf_chunks}, program={prog_chunks}, jiné={other_chunks})")
    if ctx_map:
        print(f"   S kontextovým popisem: {ctx_applied} ({100*ctx_applied/max(1,len(all_chunks)):.1f}%)")

    to_upsert = [
        (cid, txt, wtxt, meta, h) for cid, txt, wtxt, meta, h in all_chunks
        if existing_hashes.get(cid) != h
    ]
    skipped = len(all_chunks) - len(to_upsert)
    print(f"   K upsertování: {len(to_upsert)} | Přeskočeno (cache): {skipped}")

    if not to_upsert:
        return 0, 0, skipped, all_chunk_ids

    added = 0
    updated = 0

    batch_range = range(0, len(to_upsert), BATCH_SIZE)
    if HAS_TQDM:
        batch_range = tqdm(list(batch_range), desc="Embedding & upsert")

    for i in batch_range:
        batch = to_upsert[i:i + BATCH_SIZE]
        _, batch_texts, batch_weighted_texts, _, _ = zip(*batch)
        batch_texts_list = list(batch_texts)
        batch_weighted_list = list(batch_weighted_texts)
        lemmatized_texts = [lemmatize_text(t) for t in batch_texts_list]

        dense_embs = dense_model.encode(batch_texts_list, batch_size=BATCH_SIZE).tolist()
        sparse_embs = list(sparse_model.embed(batch_texts_list))
        sparse_lemma_embs = list(sparse_model.embed(lemmatized_texts))
        # sparse_weighted is BM25 over the field-repeated text, no
        # lemmatization. Query side uses the raw user query (matched against
        # the index-side TF-injected fields). simplemma is hardcoded to
        # `lang='cs'` so a lemmatised weighted vector would silently mangle
        # EN content — see backend/docs/TODO.md (detect_language broken).
        sparse_weighted_embs = list(sparse_model.embed(batch_weighted_list))

        points = []
        for j, (chunk_id, text, _wtxt, meta, content_hash) in enumerate(batch):
            if chunk_id in existing_hashes:
                updated += 1
            else:
                added += 1

            sp = sparse_embs[j]
            sp_lemma = sparse_lemma_embs[j]
            sp_weighted = sparse_weighted_embs[j]
            points.append(PointStruct(
                id=stable_uuid(chunk_id),
                vector={
                    "dense": dense_embs[j],
                    "sparse": SparseVector(
                        indices=sp.indices.tolist(),
                        values=sp.values.tolist()
                    ),
                    "sparse_lemma": SparseVector(
                        indices=sp_lemma.indices.tolist(),
                        values=sp_lemma.values.tolist()
                    ),
                    "sparse_weighted": SparseVector(
                        indices=sp_weighted.indices.tolist(),
                        values=sp_weighted.values.tolist()
                    ),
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


# Delete chunks that are no longer in the current data export
def delete_removed_chunks(
    client: QdrantClient,
    collection_name: str,
    existing_hashes: dict[str, str],
    current_chunk_ids: set[str]
) -> int:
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

# Run a few test queries to verify the collection works
def test_search(  # NOTE: smoke test only, does not test sparse_lemma vector — use test_retrieval.py for full search quality
    client: QdrantClient,
    dense_model,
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
        dense_vec = dense_model.encode([query])[0].tolist()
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

# CLI entry point: parse args, load data, process docs, clean up stale chunks
def main():
    parser = argparse.ArgumentParser(
        description='Qdrant RAG pipeline pro FAI UTB (inkrementální aktualizace)'
    )
    parser.add_argument('--content', default=str(_REPO_ROOT / 'backend' / 'data' / 'scraped' / 'usable_content.json'),
                        help='Cesta k usable_content.json (ES export)')
    parser.add_argument('--pdfs', default=str(_REPO_ROOT / 'backend' / 'data' / 'downloaded_pdfs'),
                        help='Složka s PDF soubory')
    parser.add_argument('--output', default='qdrant_database',
                        help='Cesta k Qdrant databázi (nepoužívá se, DB je v Dockeru)')
    parser.add_argument('--collection', default=COLLECTION_NAME,
                        help='Název kolekce')
    parser.add_argument('--reset', action='store_true',
                        help='Smaž celou databázi a přebuduj od začátku')
    parser.add_argument('--no-download-pdfs', action='store_true',
                        help='Přeskoč auto-download chybějících PDFek (offline mode)')
    parser.add_argument('--input-export', type=Path, default=None,
                        help='Cesta k ES JSON exportu — pokud usable_content.json chybí, '
                             'automaticky ho vygeneruje přes json_statistics')
    args = parser.parse_args()

    print("=" * 60)
    print("QDRANT RAG PIPELINE — FAI UTB")
    print("=" * 60)

    # Inicializace modelů
    print("\n🤖 Načítám dense embedding model (BGE-M3 remote API)...")
    from backend.bge_client import BgeM3Embedder
    dense_model = BgeM3Embedder()
    if not dense_model.is_available():
        print("⚠️  BGE-M3 API nedostupné, bude se používat lokální CPU fallback")

    print("🤖 Načítám sparse model (BM25)...")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    # Připojení k Qdrant
    qdrant_url = os.getenv("QDRANT_URL")
    if not qdrant_url:
        print("⚠️  QDRANT_URL není nastavena! Qdrant musí běžet v Dockeru.")
        print("   Spusťte: docker compose up -d qdrant")
        sys.exit(1)
    print(f"\n💾 Připojuji se k Qdrant serveru: {qdrant_url}")
    client = QdrantClient(url=qdrant_url, timeout=300)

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

    # Auto-generate scrape outputs (usable_content.json, pdf_urls.txt, ...) z ES exportu
    content_path = Path(args.content)
    if args.input_export and not content_path.exists():
        if not args.input_export.exists():
            print(f"❌ ES export neexistuje: {args.input_export}")
            sys.exit(1)
        print(f"\n📊 {content_path.name} chybí — generuji ze {args.input_export}")
        from backend.tools.json_statistics import run_json_stats
        run_json_stats(args.input_export, content_path.parent)

    # Auto-download chybějících PDFek proti pdf_urls.txt
    if not args.no_download_pdfs:
        from backend.ingest.pdf_download import download_missing_pdfs
        pdf_urls_file = _REPO_ROOT / 'backend' / 'data' / 'scraped' / 'pdf_urls.txt'
        if pdf_urls_file.exists():
            print("\n📥 Kontroluji a stahuji chybějící PDFka...")
            dl, sk, fl = download_missing_pdfs(Path(args.pdfs), pdf_urls_file)
            print(f"   Staženo: {dl} | Už existovalo: {sk} | Chyby: {fl}")
        else:
            print(f"\n⚠️  {pdf_urls_file} neexistuje — přeskakuji auto-download")
            print(f"   (předej --input-export <es_export.json> nebo vygeneruj přes json_statistics.py)")

    # Načti dokumenty z nového exportu
    print("\n📥 Načítám dokumenty...")
    content_resolved = Path(args.content).resolve()
    pdfs_resolved = Path(args.pdfs).resolve()
    web_docs = load_web_content(content_resolved)
    print(f"   Web docs: {len(web_docs)} (z {content_resolved})")
    pdf_docs = load_pdfs(pdfs_resolved)
    pdf_files_count = len(list(pdfs_resolved.glob('*.pdf'))) if pdfs_resolved.exists() else 0
    print(f"   PDF docs: {len(pdf_docs)} (z {pdfs_resolved}, {pdf_files_count} .pdf souborů)")
    all_documents = []
    all_documents.extend(web_docs)
    all_documents.extend(pdf_docs)

    # Synthetic meta chunks (e.g. "o chatbotovi") — deterministic, tiny,
    # matched by dense embedding on meta-queries ("Co umíš?", "K čemu jsi?").
    synthetic_docs = build_synthetic_chunks()
    all_documents.extend(synthetic_docs)
    print(f"   Synthetic docs: {len(synthetic_docs)}")

    # Scrape study programs from UTB website
    program_docs = []
    try:
        from backend.ingest.scrape_programs import build_program_chunks
        print("\n🎓 Stahuji studijní programy z UTB...")
        program_docs = build_program_chunks()
        all_documents.extend(program_docs)
        print(f"   Program docs: {len(program_docs)}")
    except Exception as e:
        print(f"⚠️  Nepodařilo se stáhnout studijní programy: {e}")
        print("   (pokračuji bez nich)")

    if not all_documents:
        print("❌ Žádné dokumenty k zpracování!")
        sys.exit(1)

    print(f"\n📊 Celkem kvalitních dokumentů: {len(all_documents)} "
          f"(web={len(web_docs)} + pdf={len(pdf_docs)} + program={len(program_docs)})")

    # Load contextual descriptions if available (generated by contextual_index.py)
    contextual_descriptions = _load_contextual_descriptions()

    # Inkrementální zpracování
    print("\n🔢 Zpracovávám dokumenty...")
    added, updated, skipped, current_ids = process_documents(
        all_documents, dense_model, sparse_model,
        client, args.collection, existing_hashes,
        contextual_descriptions=contextual_descriptions,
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
    print(f"   Celkem chunků v DB: {total}")

    test_search(client, dense_model, sparse_model, args.collection)


if __name__ == '__main__':
    main()
