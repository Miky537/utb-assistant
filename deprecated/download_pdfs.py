#!/usr/bin/env python3
"""
Stahování PDF souborů z FAI webu.
Přeskakuje soubory které vrátí 403/404, loguje výsledky.

Použití:
    python download_pdfs.py pdf_urls.txt output_folder/

Požadavky:
    pip install requests tqdm
"""

import sys
import time
import hashlib
import requests
from pathlib import Path
from urllib.parse import urlparse, unquote
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("Tip: pip install tqdm pro progress bar")


def get_filename_from_url(url: str) -> str:
    """Extrahuje název souboru z URL."""
    parsed = urlparse(url)
    path = unquote(parsed.path)
    filename = path.split('/')[-1]
    
    # Pokud není .pdf v názvu, přidej
    if not filename.lower().endswith('.pdf'):
        filename += '.pdf'
    
    # Sanitize filename
    filename = "".join(c for c in filename if c.isalnum() or c in '._-').strip()
    
    # Pokud je prázdný nebo moc krátký, použij hash URL
    if len(filename) < 5:
        filename = hashlib.md5(url.encode()).hexdigest()[:12] + '.pdf'
    
    return filename


def download_pdf(url: str, output_dir: Path, session: requests.Session) -> dict:
    """
    Stáhne jeden PDF soubor.
    Vrací dict s výsledkem.
    """
    result = {
        'url': url,
        'success': False,
        'filename': None,
        'size': 0,
        'error': None
    }
    
    try:
        # Nastav headers aby to vypadalo jako prohlížeč
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/pdf,*/*',
            'Accept-Language': 'cs,en;q=0.9',
            'Referer': 'https://fai.utb.cz/',
        }
        
        response = session.get(url, headers=headers, timeout=30, allow_redirects=True)
        
        if response.status_code == 200:
            # Zkontroluj že je to opravdu PDF
            content_type = response.headers.get('Content-Type', '')
            
            if 'pdf' in content_type.lower() or response.content[:4] == b'%PDF':
                filename = get_filename_from_url(url)
                
                # Zajisti unikátní název
                filepath = output_dir / filename
                counter = 1
                while filepath.exists():
                    name, ext = filename.rsplit('.', 1)
                    filepath = output_dir / f"{name}_{counter}.{ext}"
                    counter += 1
                
                filepath.write_bytes(response.content)
                
                result['success'] = True
                result['filename'] = filepath.name
                result['size'] = len(response.content)
            else:
                result['error'] = f"Not a PDF: {content_type}"
        else:
            result['error'] = f"HTTP {response.status_code}"
            
    except requests.Timeout:
        result['error'] = "Timeout"
    except requests.RequestException as e:
        result['error'] = str(e)[:100]
    except Exception as e:
        result['error'] = f"Error: {str(e)[:100]}"
    
    return result


def main():
    if len(sys.argv) < 3:
        print("Použití: python download_pdfs.py pdf_urls.txt output_folder/")
        print("\nVolitelné argumenty:")
        print("  --workers N    Počet paralelních stahování (default: 5)")
        print("  --delay N      Prodleva mezi requesty v sekundách (default: 0.2)")
        sys.exit(1)
    
    urls_file = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    
    # Parse optional arguments
    workers = 5
    delay = 0.2
    
    for i, arg in enumerate(sys.argv):
        if arg == '--workers' and i + 1 < len(sys.argv):
            workers = int(sys.argv[i + 1])
        elif arg == '--delay' and i + 1 < len(sys.argv):
            delay = float(sys.argv[i + 1])
    
    # Načti URL
    if not urls_file.exists():
        print(f"❌ Soubor neexistuje: {urls_file}")
        sys.exit(1)
    
    urls = [line.strip() for line in urls_file.read_text(encoding='utf-8').splitlines() if line.strip()]
    print(f"📋 Načteno {len(urls)} URL ke stažení")
    
    # Vytvoř výstupní složku
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Výstupní složka: {output_dir}")
    
    # Statistiky
    stats = {
        'success': 0,
        'failed': 0,
        'total_size': 0,
        'errors': {}
    }
    
    # Session pro connection pooling
    session = requests.Session()
    
    # Stahuj
    print(f"\n⬇️  Stahuji (workers: {workers}, delay: {delay}s)...\n")
    
    results = []
    
    if HAS_TQDM:
        pbar = tqdm(total=len(urls), desc="Stahování", unit="soubor")
    
    # Sekvenční stahování s delay (šetrnější k serveru)
    for url in urls:
        result = download_pdf(url, output_dir, session)
        results.append(result)
        
        if result['success']:
            stats['success'] += 1
            stats['total_size'] += result['size']
        else:
            stats['failed'] += 1
            error = result['error'] or 'Unknown'
            stats['errors'][error] = stats['errors'].get(error, 0) + 1
        
        if HAS_TQDM:
            pbar.update(1)
            pbar.set_postfix({'OK': stats['success'], 'Fail': stats['failed']})
        else:
            # Jednoduchý progress
            done = stats['success'] + stats['failed']
            if done % 20 == 0:
                print(f"  Zpracováno: {done}/{len(urls)} (OK: {stats['success']}, Fail: {stats['failed']})")
        
        time.sleep(delay)
    
    if HAS_TQDM:
        pbar.close()
    
    # Výsledky
    print(f"\n{'='*60}")
    print("VÝSLEDKY")
    print('='*60)
    print(f"✅ Úspěšně staženo: {stats['success']}")
    print(f"❌ Selhalo: {stats['failed']}")
    print(f"📊 Celková velikost: {stats['total_size'] / 1024 / 1024:.1f} MB")
    
    if stats['errors']:
        print(f"\n❌ Chyby:")
        for error, count in sorted(stats['errors'].items(), key=lambda x: -x[1]):
            print(f"   {error}: {count}x")
    
    # Ulož log
    log_file = output_dir / 'download_log.json'
    import json
    with open(log_file, 'w', encoding='utf-8') as f:
        json.dump({
            'stats': {
                'success': stats['success'],
                'failed': stats['failed'],
                'total_size_bytes': stats['total_size'],
                'errors': stats['errors']
            },
            'results': results
        }, f, indent=2, ensure_ascii=False)
    print(f"\n📝 Log uložen: {log_file}")
    
    # Ulož seznam úspěšně stažených
    success_file = output_dir / 'downloaded_files.txt'
    with open(success_file, 'w', encoding='utf-8') as f:
        for r in results:
            if r['success']:
                f.write(f"{r['filename']}\t{r['url']}\n")
    print(f"📝 Seznam stažených: {success_file}")


if __name__ == '__main__':
    main()