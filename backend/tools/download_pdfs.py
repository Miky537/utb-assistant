#!/usr/bin/env python3
"""
CLI wrapper nad `backend.ingest.pdf_download.download_missing_pdfs`.

Ručně stáhne PDFka uvedená v `backend/data/scraped/pdf_urls.txt` do
`backend/data/downloaded_pdfs/`. Skipne ta, která už lokálně existují.

Pro běžný workflow tohle volat nemusíš — `update_pipeline.py` si stažení
chybějících PDFek dělá sám. Tento skript je pro standalone use cases.

Usage:
    python backend/tools/download_pdfs.py
"""

import os
import sys
from pathlib import Path

# Repo root na sys.path, ať `from backend.X import Y` funguje při přímém spuštění
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

from backend.ingest.pdf_download import main

if __name__ == "__main__":
    main()
