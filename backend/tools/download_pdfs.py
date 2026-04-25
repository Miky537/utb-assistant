#!/usr/bin/env python3
"""CLI wrapper around backend.ingest.pdf_download for standalone use; the pipeline calls it automatically.

Usage:
    python backend/tools/download_pdfs.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

from backend.ingest.pdf_download import main

if __name__ == "__main__":
    main()
