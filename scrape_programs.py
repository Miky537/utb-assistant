#!/usr/bin/env python3
"""
Scrape FAI UTB study programs from the university program finder and produce
artificial chunks ready for Qdrant ingestion.

Each program becomes ONE chunk with all key info (name, degree, form, language,
description, detail URL) so that retrieval hits a single authoritative source
instead of scattered fragments across many web pages.

Usage (standalone test):
    python scrape_programs.py          # prints chunks to stdout
    python scrape_programs.py --json   # prints JSON list

Called from update_pipeline.py as:
    from scrape_programs import build_program_chunks
    docs = build_program_chunks()
"""

import argparse
import io
import json
import re
import sys

# Fix Windows console encoding
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import requests
from bs4 import BeautifulSoup

PROGRAMS_URL = (
    "https://www.utb.cz/vyhledavac-oboru/seznam-studijnich-oboru/"
    "?fakulta=fai&typ=all&forma=all&jazyk=all&tab=1"
)

REQUEST_TIMEOUT = 30

DEGREE_MAP = {
    "Bakalářské": "Bc.",
    "Magisterské": "Mgr.",
    "Doktorské": "Ph.D.",
}


# ── HTML parsing ────────────────────────────────────────────────────────────

def _extract_info_field(info_div: BeautifulSoup, label: str) -> str:
    """Extract text next to a <strong>Label:</strong> inside the info sidebar."""
    strong = info_div.find("strong", string=re.compile(rf"^\s*{re.escape(label)}\s*:"))
    if not strong:
        return ""
    parent_span = strong.find_parent("span")
    if parent_span:
        inner = parent_span.find("span")
        if inner:
            return inner.get_text(strip=True)
        # Fallback: text after the <strong> within the same parent
        text = parent_span.get_text(strip=True)
        text = re.sub(rf"^{re.escape(label)}\s*:\s*", "", text)
        return text
    return ""


def _parse_section(section) -> dict | None:
    """Parse one <section class='specialization-item'> into a dict."""
    # ── Name ────
    h3 = section.find("h3")
    if not h3:
        return None
    name = h3.get_text(strip=True)

    # ── Description ────
    item_text = section.find("div", class_="item-text")
    description = ""
    if item_text:
        p = item_text.find("p")
        if p:
            description = p.get_text(strip=True)
            # Clean up HTML entities leftovers
            description = description.replace("\u2026", "...").replace("[…]", "...").replace("[&hellip;]", "...")

    # ── Detail URL ────
    detail_url = ""
    if item_text:
        a = item_text.find("a", href=True)
        if a:
            detail_url = a["href"]

    # ── Info sidebar ────
    info_div = section.find("div", class_="specialization-item-info")
    if not info_div:
        return None

    program = _extract_info_field(info_div, "Program")
    specialization = _extract_info_field(info_div, "Specializace")
    form = _extract_info_field(info_div, "Forma")
    degree_raw = _extract_info_field(info_div, "Typ")
    language = _extract_info_field(info_div, "Jazyk")
    tuition = _extract_info_field(info_div, "Školné")

    degree_short = DEGREE_MAP.get(degree_raw, degree_raw)

    return {
        "name": name,
        "program": program,
        "specialization": specialization,
        "degree_raw": degree_raw,
        "degree": degree_short,
        "form": form,
        "language": language,
        "tuition": tuition,
        "description": description,
        "detail_url": detail_url,
    }


def fetch_programs(url: str = PROGRAMS_URL) -> list[dict]:
    """Fetch the program listing page and return parsed program dicts."""
    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"

    soup = BeautifulSoup(resp.text, "html.parser")
    sections = soup.find_all("section", class_="specialization-item")

    programs = []
    for sec in sections:
        parsed = _parse_section(sec)
        if parsed:
            programs.append(parsed)

    return programs


# ── Merge CZ/EN duplicates ─────────────────────────────────────────────────

def _merge_languages(programs: list[dict]) -> list[dict]:
    """Merge rows that differ only in language (CZ vs EN variant) into one."""
    merged: dict[str, dict] = {}

    for p in programs:
        # Key without form — CZ/EN variants often differ in available forms
        key = (p["name"], p["program"], p["specialization"], p["degree"])

        if key in merged:
            existing = merged[key]
            # Merge language
            langs = {l.strip() for l in existing["language"].split(",") if l.strip()}
            langs |= {l.strip() for l in p["language"].split(",") if l.strip()}
            existing["language"] = ", ".join(sorted(langs))
            # Merge forms
            forms = {f.strip() for f in existing["form"].split(",") if f.strip()}
            forms |= {f.strip() for f in p["form"].split(",") if f.strip()}
            existing["form"] = ", ".join(sorted(forms))
            # Keep tuition if the existing one is empty
            if not existing["tuition"] and p["tuition"]:
                existing["tuition"] = p["tuition"]
            # Keep the Czech detail URL (shorter/nicer), fall back to whichever exists
            if not existing["detail_url"] or (p["detail_url"] and "-en" not in p["detail_url"]):
                existing["detail_url"] = p["detail_url"]
            # Keep longer description
            if len(p["description"]) > len(existing["description"]):
                existing["description"] = p["description"]
        else:
            merged[key] = dict(p)

    return list(merged.values())


# ── Build artificial chunks ─────────────────────────────────────────────────

def _program_chunk_text(p: dict) -> str:
    """Build a single chunk text block for one program."""
    lines = []

    # Title line
    if p["specialization"]:
        lines.append(
            f"Studijní program: {p['program']} — Specializace: {p['specialization']} ({p['degree']})"
        )
    else:
        lines.append(f"Studijní program: {p['name']} ({p['degree']})")

    lines.append(f"Typ studia: {p['degree_raw']} ({p['degree']})")
    lines.append(f"Forma studia: {p['form']}")
    lines.append(f"Jazyk výuky: {p['language']}")
    lines.append(f"Fakulta: Fakulta aplikované informatiky (FAI), Univerzita Tomáše Bati ve Zlíně")

    if p["tuition"]:
        lines.append(f"Školné: {p['tuition']}")

    if p["description"]:
        desc = p["description"]
        # Remove trailing truncated sentence ending with [...] / […] / …
        desc = re.sub(r'\s*[^.!?]*\[(?:…|\.\.\.|\&hellip;)\]\s*$', '', desc)
        desc = re.sub(r'\s*[^.!?]*…\s*$', '', desc)
        desc = desc.strip()
        if desc:
            lines.append("")
            lines.append(desc + (f" Více na {p['detail_url']}." if p["detail_url"] else ""))
    elif p["detail_url"]:
        lines.append("")
        lines.append(f"Více informací: {p['detail_url']}")

    return "\n".join(lines)


def _program_chunk_id(p: dict) -> str:
    """Build a stable string ID for the chunk."""
    slug = re.sub(r"[^a-z0-9]+", "-", p["name"].lower().strip())
    slug = slug.strip("-")[:60]
    degree = p["degree"].replace(".", "").lower()
    lang = "en" if p.get("language", "").lower() in ("en", "angličtina", "english") else "cs"
    return f"program_{slug}_{degree}_{lang}"


def build_program_chunks() -> list[dict]:
    """Fetch programs and return document dicts ready for process_documents().

    Each dict follows the same schema as load_web_content / load_pdfs output
    in update_pipeline.py so it can be processed by the same chunking and
    upsert pipeline.
    """
    raw = fetch_programs()
    # Keep each language variant as a separate chunk for cleaner embeddings.
    # (Previously merged via _merge_languages, but mixed-language chunks
    # dilute vector similarity for monolingual queries.)
    programs = raw

    documents = []
    for p in programs:
        text = _program_chunk_text(p)
        doc_id = _program_chunk_id(p)

        documents.append({
            "id": doc_id,
            "title": f"Studijní program: {p['name']}" + (
                f" — {p['specialization']}" if p["specialization"] else ""
            ) + f" ({p['degree']})",
            "text": text,
            "source": p["detail_url"] or PROGRAMS_URL,
            "source_type": "web",
            "url": p["detail_url"] or PROGRAMS_URL,
            "language": "en" if p.get("language", "").lower() in ("en", "angličtina", "english") else "cs",
            "document_kind": "study_program",
            "page_category": "study_program",
            "program": (
                f"{p['program']} {p['specialization']}" if p["specialization"]
                else p["program"] or p["name"]
            ),
            # Single-chunk document — no further splitting needed
            "_prebuilt_chunk": True,
        })

    return documents


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Scrape FAI study programs from UTB")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    print(f"Fetching programs from UTB...", file=sys.stderr)
    docs = build_program_chunks()
    print(f"Found {len(docs)} programs (after merging CZ/EN).", file=sys.stderr)

    if args.json:
        print(json.dumps(docs, ensure_ascii=False, indent=2))
    else:
        for doc in docs:
            print("=" * 70)
            print(f"ID:    {doc['id']}")
            print(f"Title: {doc['title']}")
            print(f"URL:   {doc['url']}")
            print("-" * 70)
            print(doc["text"])
            print()


if __name__ == "__main__":
    main()
