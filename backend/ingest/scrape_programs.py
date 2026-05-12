#!/usr/bin/env python3
"""Scrape FAI UTB study programs and build chunks for Qdrant ingestion."""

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

# Extract a field value from the info sidebar (e.g. "Program: ...").
def _extract_info_field(info_div: BeautifulSoup, label: str) -> str:
    strong = info_div.find("strong", string=re.compile(rf"^\s*{re.escape(label)}\s*:"))
    if not strong:
        return ""
    parent_span = strong.find_parent("span")
    if parent_span:
        inner = parent_span.find("span")
        if inner:
            return inner.get_text(strip=True)
        text = parent_span.get_text(strip=True)
        text = re.sub(rf"^{re.escape(label)}\s*:\s*", "", text)
        return text
    return ""


# Parse one program section from the HTML.
def _parse_section(section) -> dict | None:
    h3 = section.find("h3")
    if not h3:
        return None
    name = h3.get_text(strip=True)

    item_text = section.find("div", class_="item-text")
    description = ""
    if item_text:
        p = item_text.find("p")
        if p:
            description = p.get_text(strip=True)
            description = description.replace("\u2026", "...").replace("[…]", "...").replace("[&hellip;]", "...")

    detail_url = ""
    if item_text:
        a = item_text.find("a", href=True)
        if a:
            detail_url = a["href"]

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


# Fetch the UTB program listing page and parse all program sections.
def fetch_programs(url: str = PROGRAMS_URL) -> list[dict]:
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


# ── Build artificial chunks ─────────────────────────────────────────────────

# Build the chunk text for one program.
def _program_chunk_text(p: dict) -> str:
    lines = []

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
        # Strip trailing truncated sentence with [...] / […] / …
        desc = re.sub(r'\s*[^.!?]*\[(?:…|\.\.\.|\&hellip;)\]\s*$', '', desc)
        desc = re.sub(r'\s*[^.!?]*…\s*$', '', desc)
        desc = desc.strip()
        if desc:
            lines.append("")
            lines.append(desc + (f" Více na {p['detail_url']}." if p["detail_url"] else ""))
    elif p["detail_url"]:
        lines.append("")
        lines.append(f"Více informací: {p['detail_url']}")

    # Connector lines — link the artificial program chunk to the canonical
    # admissions page for this degree. Without this, queries like
    # "podmínky přijetí na SWI Mgr" find either the program chunk (no
    # admission info) or the general admissions page (no program info),
    # never both. The connector gives CE one chunk with lexical anchors
    # for "podmínky přijetí" + program name + degree level.
    # Payload-keyed (driven by `p['degree']`), not per-query.
    _ADMISSIONS_SLUG = {
        'Bc.':   'bakalarske-studium',
        'Mgr.':  'magisterske-studium',
        'Ing.':  'magisterske-studium',
        'Ph.D.': 'doktorske-studium',
    }
    admissions_slug = _ADMISSIONS_SLUG.get(p['degree'])
    if admissions_slug:
        lines.append("")
        lines.append(
            f"Podmínky přijetí na tento studijní program (požadavky pro uchazeče, "
            f"termíny přihlášek, administrativní poplatky, postup podání e-přihlášky) "
            f"najdete na obecné stránce přijímacího řízení: "
            f"https://fai.utb.cz/studium/prijimaci-rizeni/{admissions_slug}/"
        )

    return "\n".join(lines)


# Stable string ID for deduplication across pipeline runs.
def _program_chunk_id(p: dict) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", p["name"].lower().strip())
    slug = slug.strip("-")[:60]
    degree = p["degree"].replace(".", "").lower()
    lang = "en" if p.get("language", "").lower() in ("en", "angličtina", "english") else "cs"
    return f"program_{slug}_{degree}_{lang}"


# Fetch all programs and build document dicts for Qdrant ingestion.
def build_program_chunks() -> list[dict]:
    raw = fetch_programs()
    # Each language variant is a separate chunk for cleaner embeddings.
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
                f"{p['program']} — {p['specialization']}" if p["specialization"]
                else p["program"] or p["name"]
            ),
            "degree_level": {
                "Bc.": "bachelors",
                "Mgr.": "masters",
                "Ing.": "masters",
                "Ph.D.": "doctoral",
            }.get(p["degree"], ""),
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
