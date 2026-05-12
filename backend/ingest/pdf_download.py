"""Download missing PDFs listed in pdf_urls.txt; skip files already on disk."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from backend.ingest.pdf_extraction import _url_to_pdf_filename

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False


_DEFAULT_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}
_CHUNK_SIZE = 8192


def _load_urls(pdf_urls_file: Path) -> list[str]:
    urls: list[str] = []
    for line in pdf_urls_file.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            urls.append(line)
    return urls


def _download_one(url: str, dest: Path, timeout: int) -> tuple[str, bool, str]:
    try:
        response = requests.get(url, headers=_DEFAULT_HEADERS, timeout=timeout, stream=True)
        response.raise_for_status()
        # Buffer chunks; check first 5 bytes for %PDF- magic before persisting.
        # The WordPress mdocs source emits renamed .docx/.doc/.ppt/.zip files
        # with .pdf extensions; pdfplumber.open() then fails silently and the
        # file is dropped from indexing but squats the filename forever (skip
        # -on-exists upstream is filename-based). Reject at download.
        chunks: list[bytes] = []
        head: bytes = b""
        for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
            if not chunk:
                continue
            chunks.append(chunk)
            if len(head) < 5:
                head = b"".join(chunks)[:5]
        if not head.startswith(b"%PDF-"):
            quarantine = dest.parent / "_quarantine.txt"
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            size = sum(len(c) for c in chunks)
            with quarantine.open("a", encoding="utf-8") as fh:
                fh.write(f"{url}\t{size} bytes\tmagic={head!r}\n")
            return (url, False, f"not PDF (magic={head!r}, {size} B)")
        with open(dest, 'wb') as f:
            for chunk in chunks:
                f.write(chunk)
        return (url, True, f"OK ({dest.stat().st_size // 1024} KB)")
    except requests.exceptions.Timeout:
        return (url, False, f"timeout po {timeout}s")
    except requests.exceptions.HTTPError as e:
        return (url, False, f"HTTP {e.response.status_code}")
    except requests.exceptions.RequestException as e:
        return (url, False, f"req error: {str(e)[:100]}")
    except OSError as e:
        return (url, False, f"IO error: {str(e)[:100]}")


def download_missing_pdfs(
    pdf_dir: Path,
    pdf_urls_file: Path,
    max_workers: int = 5,
    timeout: int = 30,
    on_failure: list[tuple[str, str]] | None = None,
) -> tuple[int, int, int]:
    """Download URLs from pdf_urls_file into pdf_dir; returns (downloaded, skipped, failed)."""
    if not pdf_urls_file.exists():
        return (0, 0, 0)

    pdf_dir.mkdir(parents=True, exist_ok=True)
    urls = _load_urls(pdf_urls_file)
    if not urls:
        return (0, 0, 0)

    existing = {p.name for p in pdf_dir.glob('*.pdf')}
    to_download: list[tuple[str, Path]] = []
    skipped = 0
    for url in urls:
        filename = _url_to_pdf_filename(url)
        if filename in existing:
            skipped += 1
        else:
            to_download.append((url, pdf_dir / filename))

    if not to_download:
        return (0, skipped, 0)

    downloaded = 0
    failed = 0
    iterator = (
        tqdm(total=len(to_download), desc="Stahování PDF", unit="pdf")
        if _HAS_TQDM else None
    )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_download_one, url, dest, timeout): url
            for url, dest in to_download
        }
        for future in as_completed(futures):
            try:
                url, ok, msg = future.result()
            except Exception as e:
                failed += 1
                if on_failure is not None:
                    on_failure.append((futures[future], f"unexpected: {e}"))
                if iterator is not None:
                    iterator.update(1)
                continue
            if ok:
                downloaded += 1
            else:
                failed += 1
                if on_failure is not None:
                    on_failure.append((url, msg))
            if iterator is not None:
                iterator.update(1)

    if iterator is not None:
        iterator.close()

    return (downloaded, skipped, failed)


def _print_summary(downloaded: int, skipped: int, failed: int, elapsed: float) -> None:
    print()
    print("=" * 40)
    print("📊 STATISTIKY")
    print("=" * 40)
    print(f"✅ Staženo:        {downloaded}")
    print(f"⏭  Už existovalo: {skipped}")
    print(f"❌ Chyby:          {failed}")
    print(f"⏱  Čas:           {elapsed:.1f}s")


def main() -> None:
    """Standalone CLI entry point."""
    project_root = Path(__file__).resolve().parent.parent.parent
    pdf_urls_file = project_root / "backend" / "data" / "scraped" / "pdf_urls.txt"
    pdf_dir = project_root / "backend" / "data" / "downloaded_pdfs"

    if not pdf_urls_file.exists():
        print(f"❌ Soubor {pdf_urls_file} nebyl nalezen!")
        sys.exit(1)

    failures: list[tuple[str, str]] = []
    start = time.time()
    downloaded, skipped, failed = download_missing_pdfs(
        pdf_dir, pdf_urls_file, on_failure=failures
    )
    elapsed = time.time() - start

    _print_summary(downloaded, skipped, failed, elapsed)

    if failures:
        log_path = Path("pdf_error_info.txt")
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f"PDF download errors — {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 70 + "\n\n")
            for url, msg in failures:
                f.write(f"URL: {url}\n  → {msg}\n\n")
        print(f"📝 Detailní log chyb: {log_path}")


if __name__ == "__main__":
    main()
