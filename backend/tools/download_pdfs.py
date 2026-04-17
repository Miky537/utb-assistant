#!/usr/bin/env python3
"""
Skript pro stahování PDF souborů ze seznamu URL adres.
Čte soubor pdf_urls.txt a stahuje všechny uvedené soubory.
"""

import os
import sys
import time
import requests
from urllib.parse import urlparse, unquote
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Konfigurace
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
INPUT_FILE = os.path.join(_PROJECT_ROOT, "backend/data/scraped/pdf_urls.txt")
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "backend/data/downloaded_pdfs")
MAX_WORKERS = 5  # Počet paralelních stahování
TIMEOUT = 30  # Timeout pro stahování v sekundách
CHUNK_SIZE = 8192  # Velikost chunků pro stahování


def extract_filename_from_url(url: str) -> str:
    """Extrahuje název souboru z URL adresy."""
    parsed = urlparse(url)

    # mdocs plugin: ?mdocs-file=12345 → mdocs_12345.pdf
    if 'mdocs-file=' in parsed.query:
        for part in parsed.query.split('&'):
            if part.startswith('mdocs-file='):
                file_id = part.split('=', 1)[1]
                return f"mdocs_{file_id}.pdf"

    path = unquote(parsed.path)
    filename = os.path.basename(path)

    # Pokud URL nekončí na .pdf, přidáme příponu
    if not filename.lower().endswith('.pdf'):
        filename = filename + '.pdf' if filename else 'unknown.pdf'

    # Pokud je název prázdný, vytvoříme hash z URL
    if not filename or filename == '.pdf':
        filename = f"file_{hash(url) % 100000}.pdf"

    return filename


def sanitize_filename(filename: str) -> str:
    """Odstraní neplatné znaky z názvu souboru."""
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    return filename


def download_file(url: str, output_dir: str) -> tuple[str, bool, str]:
    """
    Stáhne soubor z URL adresy.
    
    Returns:
        tuple: (url, úspěch, zpráva)
    """
    try:
        url = url.strip()
        if not url:
            return (url, False, "Prázdná URL")
        
        # Získání názvu souboru
        filename = sanitize_filename(extract_filename_from_url(url))
        filepath = os.path.join(output_dir, filename)
        
        # Kontrola, zda soubor již existuje
        if os.path.exists(filepath):
            # Přidáme timestamp pro unikátnost
            base, ext = os.path.splitext(filename)
            filename = f"{base}_{int(time.time() * 1000)}{ext}"
            filepath = os.path.join(output_dir, filename)
        
        # Stažení souboru
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=TIMEOUT, stream=True)
        response.raise_for_status()
        
        # Kontrola content-type (volitelné varování)
        content_type = response.headers.get('Content-Type', '')
        if 'pdf' not in content_type.lower() and 'octet-stream' not in content_type.lower():
            pass  # Pokračujeme i tak, některé servery neposílají správný content-type
        
        # Uložení souboru
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        
        size_kb = downloaded / 1024
        return (url, True, f"Staženo: {filename} ({size_kb:.1f} KB)")
        
    except requests.exceptions.Timeout:
        return (url, False, f"Timeout po {TIMEOUT}s")
    except requests.exceptions.ConnectionError as e:
        return (url, False, f"Chyba připojení: {str(e)[:100]}")
    except requests.exceptions.HTTPError as e:
        return (url, False, f"HTTP chyba: {e.response.status_code}")
    except requests.exceptions.RequestException as e:
        return (url, False, f"Chyba požadavku: {str(e)[:100]}")
    except IOError as e:
        return (url, False, f"Chyba zápisu: {str(e)[:100]}")
    except Exception as e:
        return (url, False, f"Neočekávaná chyba: {str(e)[:100]}")


def print_progress_bar(current: int, total: int, success: int, errors: int, bar_length: int = 40):
    """Vykreslí progress bar do terminálu."""
    percent = current / total
    filled = int(bar_length * percent)
    bar = "█" * filled + "░" * (bar_length - filled)
    
    # Vyčistí řádek a vypíše nový stav
    print(f"\r📥 [{bar}] {current}/{total} (✅{success} ❌{errors})", end="", flush=True)


def load_urls(filepath: str) -> list[str]:
    """Načte URL adresy ze souboru."""
    urls = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):  # Ignoruj prázdné řádky a komentáře
                    urls.append(line)
    except FileNotFoundError:
        print(f"❌ Soubor '{filepath}' nebyl nalezen!")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Chyba při čtení souboru: {e}")
        sys.exit(1)
    
    return urls


def main():
    LOG_FILE = "pdf_error_info.txt"
    
    # Načtení URL adres
    urls = load_urls(INPUT_FILE)
    total = len(urls)
    
    if total == 0:
        print("⚠️  Soubor neobsahuje žádné URL adresy.")
        sys.exit(0)
    
    # Vytvoření výstupního adresáře
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    # Stahování souborů paralelně
    success_count = 0
    error_count = 0
    logs = []
    
    start_time = time.time()
    
    # Hlavička logu
    logs.append("=" * 70)
    logs.append(f"PDF Downloader - Log stahování")
    logs.append(f"Spuštěno: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    logs.append(f"Vstupní soubor: {INPUT_FILE}")
    logs.append(f"Výstupní adresář: {OUTPUT_DIR}/")
    logs.append(f"Počet URL: {total}")
    logs.append(f"Paralelní vlákna: {MAX_WORKERS}")
    logs.append("=" * 70)
    logs.append("")
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Odeslání všech úloh
        futures = {executor.submit(download_file, url, OUTPUT_DIR): url for url in urls}
        
        # Počáteční progress bar
        print_progress_bar(0, total, 0, 0)
        
        # Zpracování výsledků jak přicházejí
        for i, future in enumerate(as_completed(futures), 1):
            url, success, message = future.result()
            
            if success:
                success_count += 1
                logs.append(f"[{i}/{total}] ✅ OK")
                logs.append(f"    URL: {url}")
                logs.append(f"    {message}")
            else:
                error_count += 1
                logs.append(f"[{i}/{total}] ❌ CHYBA")
                logs.append(f"    URL: {url}")
                logs.append(f"    Chyba: {message}")
            logs.append("")
            
            # Aktualizace progress baru
            print_progress_bar(i, total, success_count, error_count)
    
    elapsed = time.time() - start_time
    
    print()  # Nový řádek po progress baru
    
    # Souhrn do logu
    logs.append("=" * 70)
    logs.append("SOUHRN")
    logs.append("=" * 70)
    logs.append(f"Úspěšně staženo: {success_count}/{total}")
    logs.append(f"Chyby: {error_count}/{total}")
    logs.append(f"Celkový čas: {elapsed:.1f}s")
    logs.append(f"Dokončeno: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Uložení logu do souboru
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        f.write("\n".join(logs))
    
    # Výpis statistik do terminálu
    print()
    print("=" * 40)
    print("📊 STATISTIKY")
    print("=" * 40)
    print(f"✅ Úspěšně staženo: {success_count}/{total}")
    print(f"❌ Chyby:           {error_count}/{total}")
    print(f"⏱️  Celkový čas:     {elapsed:.1f}s")
    print(f"📁 Soubory:         {OUTPUT_DIR}/")
    print(f"📝 Kompletní log:   {LOG_FILE}")


if __name__ == "__main__":
    main()