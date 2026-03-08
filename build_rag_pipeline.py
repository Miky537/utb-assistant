#!/usr/bin/env python3
"""
Kompletní RAG pipeline pro FAI UTB asistenta.
1. Načte usable_content.json (text ze stránek)
2. Extrahuje text z PDF souborů
3. Rozdělí na chunky
4. Vytvoří embeddingy a uloží do ChromaDB

Použití:
    python build_rag_pipeline.py --content usable_content.json --pdfs downloaded_pdfs/ --output rag_database/

Požadavky:
    pip install chromadb sentence-transformers pdfplumber tqdm
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Generator

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False
    print("⚠️  pdfplumber není nainstalován, PDF nebudou zpracována")
    print("   Instalace: pip install pdfplumber")

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False
    print("❌ chromadb není nainstalován!")
    print("   Instalace: pip install chromadb")
    sys.exit(1)

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    print("❌ sentence-transformers není nainstalován!")
    print("   Instalace: pip install sentence-transformers")
    sys.exit(1)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# =============================================================================
# CHUNKING
# =============================================================================

def clean_text(text: str) -> str:
    """Vyčistí text od přebytečných mezer a speciálních znaků."""
    if not text:
        return ""
    # Odstraň HTML entity
    text = re.sub(r'&[a-zA-Z]+;', ' ', text)
    # Odstraň speciální znaky ale zachovej české
    text = re.sub(r'[^\w\s\.\,\!\?\-\:\;\(\)áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]', ' ', text)
    # Normalizuj whitespace
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Rozdělí text na chunky podle počtu slov.
    
    Args:
        text: Vstupní text
        chunk_size: Cílový počet slov na chunk
        overlap: Počet slov překryvu mezi chunky
    
    Returns:
        Seznam chunků
    """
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
        
        # Zabráníme nekonečné smyčce
        if start >= len(words) - overlap:
            break
    
    return chunks


# =============================================================================
# PDF EXTRACTION
# =============================================================================

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extrahuje text z PDF souboru."""
    if not HAS_PDFPLUMBER:
        return ""
    
    try:
        text_parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        
        return '\n'.join(text_parts)
    except Exception as e:
        print(f"  ⚠️  Chyba při čtení {pdf_path.name}: {e}")
        return ""


def process_pdfs(pdf_dir: Path) -> list[dict]:
    """Zpracuje všechny PDF v adresáři."""
    documents = []
    
    if not pdf_dir.exists():
        print(f"⚠️  Složka {pdf_dir} neexistuje")
        return documents
    
    pdf_files = list(pdf_dir.glob('*.pdf'))
    print(f"📄 Nalezeno {len(pdf_files)} PDF souborů")
    
    iterator = tqdm(pdf_files, desc="Extrakce PDF") if HAS_TQDM else pdf_files
    
    for pdf_path in iterator:
        text = extract_text_from_pdf(pdf_path)
        
        if text and len(text) > 100:
            documents.append({
                'id': f"pdf_{pdf_path.stem}",
                'source': str(pdf_path.name),
                'source_type': 'pdf',
                'title': pdf_path.stem.replace('_', ' ').replace('-', ' '),
                'text': text,
                'url': None
            })
    
    print(f"✅ Extrahováno {len(documents)} PDF dokumentů")
    return documents


# =============================================================================
# WEB CONTENT PROCESSING
# =============================================================================

def process_web_content(content_file: Path) -> list[dict]:
    """Načte a zpracuje usable_content.json."""
    documents = []
    
    if not content_file.exists():
        print(f"⚠️  Soubor {content_file} neexistuje")
        return documents
    
    with open(content_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"📄 Načteno {len(data)} záznamů z webu")
    
    for item in data:
        # Spoj všechny části obsahu
        text_parts = []
        
        for part_type, part_text in item.get('content_parts', []):
            if part_text:
                text_parts.append(part_text)
        
        full_text = '\n'.join(text_parts)
        
        if full_text and len(full_text) > 50:
            documents.append({
                'id': f"web_{item.get('id', 'unknown')}",
                'source': item.get('url', 'unknown'),
                'source_type': 'web',
                'title': item.get('title', ''),
                'text': full_text,
                'url': item.get('url'),
                'post_type': item.get('post_type'),
                'tags': item.get('tags', []),
                'language': item.get('language', 'cs')
            })
    
    print(f"✅ Zpracováno {len(documents)} webových dokumentů")
    return documents


# =============================================================================
# EMBEDDING & VECTOR DB
# =============================================================================

def create_chunks_with_metadata(documents: list[dict], chunk_size: int = 500, overlap: int = 50) -> tuple[list[str], list[dict], list[str]]:
    """
    Vytvoří chunky ze všech dokumentů a zachová metadata.
    
    Returns:
        (texts, metadatas, ids) - pro ChromaDB
    """
    texts = []
    metadatas = []
    ids = []
    
    print(f"\n📝 Vytvářím chunky (chunk_size={chunk_size}, overlap={overlap})...")
    
    iterator = tqdm(documents, desc="Chunking") if HAS_TQDM else documents
    
    for doc in iterator:
        # Přidej titulek k textu pro lepší kontext
        full_text = doc['title'] + '\n\n' + doc['text'] if doc['title'] else doc['text']
        chunks = chunk_text(full_text, chunk_size, overlap)
        
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc['id']}_chunk_{i}"
            
            texts.append(chunk)
            ids.append(chunk_id)
            metadatas.append({
                'source': doc['source'],
                'source_type': doc['source_type'],
                'title': doc['title'][:200] if doc['title'] else '',
                'url': doc.get('url') or '',
                'chunk_index': i,
                'total_chunks': len(chunks),
                'language': doc.get('language', 'cs')
            })
    
    print(f"✅ Vytvořeno {len(texts)} chunků z {len(documents)} dokumentů")
    return texts, metadatas, ids


def build_vector_database(
    texts: list[str],
    metadatas: list[dict],
    ids: list[str],
    output_dir: Path,
    model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    collection_name: str = "fai_utb",
    batch_size: int = 100
):
    """
    Vytvoří embeddingy a uloží do ChromaDB.
    """
    print(f"\n🤖 Načítám embedding model: {model_name}")
    print("   (První spuštění stáhne model ~1GB)")
    
    model = SentenceTransformer(model_name)
    
    print(f"\n💾 Vytvářím ChromaDB v: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Inicializace ChromaDB
    client = chromadb.PersistentClient(path=str(output_dir))
    
    # Smaž existující kolekci pokud existuje
    try:
        client.delete_collection(collection_name)
    except:
        pass
    
    collection = client.create_collection(
        name=collection_name,
        metadata={"description": "FAI UTB knowledge base"}
    )
    
    print(f"\n🔢 Generuji embeddingy pro {len(texts)} chunků...")
    
    # Zpracuj po dávkách
    total_batches = (len(texts) + batch_size - 1) // batch_size
    
    if HAS_TQDM:
        batch_iterator = tqdm(range(0, len(texts), batch_size), desc="Embedding", total=total_batches)
    else:
        batch_iterator = range(0, len(texts), batch_size)
    
    for i in batch_iterator:
        batch_texts = texts[i:i+batch_size]
        batch_metadatas = metadatas[i:i+batch_size]
        batch_ids = ids[i:i+batch_size]
        
        # Vytvoř embeddingy
        embeddings = model.encode(batch_texts, show_progress_bar=False).tolist()
        
        # Ulož do ChromaDB
        collection.add(
            embeddings=embeddings,
            documents=batch_texts,
            metadatas=batch_metadatas,
            ids=batch_ids
        )
    
    print(f"\n✅ Databáze vytvořena!")
    print(f"   Kolekce: {collection_name}")
    print(f"   Počet dokumentů: {collection.count()}")
    
    return client, collection


def test_search(collection, model: SentenceTransformer, query: str, n_results: int = 3):
    """Otestuje vyhledávání v databázi."""
    print(f"\n🔍 Testovací dotaz: '{query}'")
    
    query_embedding = model.encode([query]).tolist()
    
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=['documents', 'metadatas', 'distances']
    )
    
    print(f"\nNalezeno {len(results['documents'][0])} výsledků:\n")
    
    for i, (doc, meta, dist) in enumerate(zip(
        results['documents'][0],
        results['metadatas'][0],
        results['distances'][0]
    )):
        print(f"--- Výsledek {i+1} (distance: {dist:.4f}) ---")
        print(f"Zdroj: {meta.get('title', 'N/A')[:60]}")
        print(f"URL: {meta.get('url', 'N/A')}")
        print(f"Text: {doc[:200]}...")
        print()


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Build RAG pipeline for FAI UTB')
    parser.add_argument('--content', type=str, default='fai_analysis_output/usable_content.json',
                        help='Cesta k usable_content.json')
    parser.add_argument('--pdfs', type=str, default='downloaded_pdfs',
                        help='Složka s PDF soubory')
    parser.add_argument('--output', type=str, default='rag_database',
                        help='Výstupní složka pro ChromaDB')
    parser.add_argument('--model', type=str, 
                        default='sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
                        help='Embedding model')
    parser.add_argument('--chunk-size', type=int, default=500,
                        help='Velikost chunku ve slovech')
    parser.add_argument('--overlap', type=int, default=50,
                        help='Překryv chunků ve slovech')
    parser.add_argument('--test-query', type=str, default=None,
                        help='Testovací dotaz po vytvoření DB')
    
    args = parser.parse_args()
    
    print("="*60)
    print("RAG PIPELINE - FAI UTB")
    print("="*60)
    
    # 1. Načti dokumenty
    print("\n📥 FÁZE 1: Načítání dokumentů")
    print("-"*40)
    
    all_documents = []
    
    # Web content
    web_docs = process_web_content(Path(args.content))
    all_documents.extend(web_docs)
    
    # PDF
    if HAS_PDFPLUMBER:
        pdf_docs = process_pdfs(Path(args.pdfs))
        all_documents.extend(pdf_docs)
    
    if not all_documents:
        print("❌ Žádné dokumenty k zpracování!")
        sys.exit(1)
    
    print(f"\n📊 Celkem dokumentů: {len(all_documents)}")
    
    # 2. Chunking
    print("\n📝 FÁZE 2: Chunking")
    print("-"*40)
    
    texts, metadatas, ids = create_chunks_with_metadata(
        all_documents,
        chunk_size=args.chunk_size,
        overlap=args.overlap
    )
    
    # 3. Embeddingy a DB
    print("\n🔢 FÁZE 3: Embeddingy a vektorová DB")
    print("-"*40)
    
    client, collection = build_vector_database(
        texts, metadatas, ids,
        output_dir=Path(args.output),
        model_name=args.model
    )
    
    # 4. Test
    print("\n🧪 FÁZE 4: Testování")
    print("-"*40)
    
    # Načti model pro test
    model = SentenceTransformer(args.model)
    
    # Default test queries
    test_queries = [
        "státní závěrečné zkoušky",
        "přijímací řízení",
        "studijní program informatika"
    ]
    
    if args.test_query:
        test_queries = [args.test_query]
    
    for query in test_queries:
        test_search(collection, model, query)
    
    print("\n" + "="*60)
    print("✅ HOTOVO!")
    print("="*60)
    print(f"\nDatabáze uložena v: {args.output}/")
    print(f"Použij ji v dalším skriptu pro chatbota.")


if __name__ == '__main__':
    main()