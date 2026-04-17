#!/usr/bin/env python3
"""
Cleanup script for downloaded_pdfs folder.

Pass 1: Remove timestamp-suffix duplicates.
        Real download timestamps are 10+ digit millisecond numbers (_1768649111109).
        Legitimate numeric parts of filenames (mdocs_10020, Blockchain_06) are ≤5 digits
        and are left untouched.

Pass 2: Remove files that pdfplumber cannot open or that have 0 pages.

Usage:
    python clean_pdfs.py              # dry run — shows what would be deleted
    python clean_pdfs.py --delete     # actually deletes
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    import pdfplumber
except ImportError:
    print("❌ pdfplumber not installed: pip install pdfplumber")
    sys.exit(1)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PDF_DIR = _PROJECT_ROOT / "backend" / "data" / "downloaded_pdfs"

# Only match 10+ digit suffixes — real millisecond timestamps (e.g. _1768649111109)
# This avoids matching legitimate numeric parts like _10020 or _06
TIMESTAMP_RE = re.compile(r'^(.+)(_\d{10,})$')


def find_duplicates(pdf_dir: Path) -> tuple[list[Path], list[Path]]:
    """
    Group PDFs by base name (stripping any 10+ digit timestamp suffix).
    Returns (to_delete, to_keep).
    """
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in sorted(pdf_dir.glob("*.pdf")):
        m = TIMESTAMP_RE.match(f.stem)
        base = m.group(1) if m else f.stem
        groups[base].append(f)

    to_delete = []
    to_keep = []
    for base, files in groups.items():
        if len(files) == 1:
            to_keep.extend(files)
            continue
        # Keep the file whose stem exactly equals base (no timestamp suffix)
        canonical = [f for f in files if f.stem == base]
        if canonical:
            to_keep.append(canonical[0])
            to_delete.extend(f for f in files if f != canonical[0])
        else:
            # No clean canonical — keep the alphabetically first one
            files_sorted = sorted(files, key=lambda f: f.stem)
            to_keep.append(files_sorted[0])
            to_delete.extend(files_sorted[1:])

    return to_delete, to_keep


def find_invalid(files: list[Path]) -> tuple[list[Path], list[Path]]:
    """
    Try opening each PDF with pdfplumber.
    Returns (invalid, valid).
    """
    invalid = []
    valid = []
    total = len(files)
    for i, f in enumerate(files, 1):
        print(f"\r  Checking {i}/{total}: {f.name[:55]:<55}", end="", flush=True)
        try:
            with pdfplumber.open(f) as pdf:
                if len(pdf.pages) == 0:
                    invalid.append(f)
                    continue
                pdf.pages[0].extract_text()   # surface encrypted / broken files
            valid.append(f)
        except Exception:
            invalid.append(f)
    print()
    return invalid, valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delete", action="store_true",
                        help="Actually delete files (default: dry run)")
    parser.add_argument("--dir", default=str(PDF_DIR),
                        help="Path to PDF folder")
    args = parser.parse_args()

    pdf_dir = Path(args.dir)
    if not pdf_dir.exists():
        print(f"❌ Folder not found: {pdf_dir}")
        sys.exit(1)

    all_pdfs = list(pdf_dir.glob("*.pdf"))
    print(f"📂 Found {len(all_pdfs)} PDF files in {pdf_dir}\n")

    # ── Pass 1: timestamp duplicates ─────────────────────────────────────────
    print("=== Pass 1: Timestamp-suffix duplicates ===")
    dup_delete, after_dedup = find_duplicates(pdf_dir)
    print(f"  Duplicates to remove : {len(dup_delete)}")
    print(f"  Unique files kept    : {len(after_dedup)}")
    if dup_delete:
        print("  Examples:")
        for f in dup_delete[:8]:
            print(f"    ✗ {f.name}")
        if len(dup_delete) > 8:
            print(f"    … and {len(dup_delete) - 8} more")

    # ── Pass 2: invalid / corrupt ─────────────────────────────────────────────
    print(f"\n=== Pass 2: Invalid / corrupt PDFs ({len(after_dedup)} files to check) ===")
    inv_delete, valid_files = find_invalid(after_dedup)
    print(f"  Invalid/corrupt      : {len(inv_delete)}")
    print(f"  Valid files          : {len(valid_files)}")
    if inv_delete:
        print("  Examples:")
        for f in inv_delete[:8]:
            print(f"    ✗ {f.name}")
        if len(inv_delete) > 8:
            print(f"    … and {len(inv_delete) - 8} more")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_delete = dup_delete + inv_delete
    print(f"\n{'='*55}")
    print(f"Total to delete  : {len(total_delete)} / {len(all_pdfs)}")
    print(f"Clean PDFs left  : {len(valid_files)}")

    if not args.delete:
        print("\n⚠️  DRY RUN — nothing deleted. Re-run with --delete to apply.")
        return

    print("\n🗑️  Deleting...")
    deleted = 0
    for f in total_delete:
        try:
            f.unlink()
            deleted += 1
        except Exception as e:
            print(f"  ⚠️  Could not delete {f.name}: {e}")

    print(f"✅ Deleted {deleted} files. {len(valid_files)} clean PDFs remain.")


if __name__ == "__main__":
    main()
