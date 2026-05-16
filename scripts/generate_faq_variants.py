#!/usr/bin/env python3
"""Generate Czech paraphrase variants for FAQ YAMLs via Ollama qwen3:14b.

Usage:
    python scripts/generate_faq_variants.py --bootstrap        # create 15 stubs
    python scripts/generate_faq_variants.py data/faq/foo.yaml  # fill variants (Task C1)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

import requests

from backend.config import _normalize_faq_query
from backend.constants import (
    OLLAMA_DEFAULT_URL,
    OLLAMA_JUDGE_MODEL_DEFAULT,
    OLLAMA_NUM_CTX,
)
from backend.ingest.faq_loader import load_faq_yaml, validate_payload

_FAQ_DIR = Path(__file__).resolve().parent.parent / "data" / "faq"


_BOOTSTRAP = [
    # kontakty (4) — current FAI students
    ("faq_uradni_hodiny",            "kontakty",  "Jaké jsou úřední hodiny studijního oddělení FAI?",
        "https://fai.utb.cz/studium/studijni-oddeleni/uredni-hodiny/"),
    ("faq_lokace_studijni_odd",      "kontakty",  "Kde najdu studijní oddělení FAI? (budova, patro, adresa)",
        "https://fai.utb.cz/studium/studijni-oddeleni/kontakty/"),
    ("faq_vedouci_studijni_odd",     "kontakty",  "Jak kontaktovat vedoucí studijního oddělení?",
        "https://fai.utb.cz/studium/studijni-oddeleni/kontakty/"),
    ("faq_prodekan_pro_studium",     "kontakty",  "Kdo je proděkan pro studium na FAI?",
        "https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/"),
    # studium (3)
    ("faq_uznani_predmetu",          "studium",   "Jak požádat o uznání předmětu z předchozího studia?",
        "https://fai.utb.cz/studium/studijni-oddeleni/zadosti-formulare/"),
    ("faq_prerusit_studium",         "studium",   "Jak přerušit studium na FAI UTB?",
        "https://fai.utb.cz/studium/studijni-oddeleni/zadosti-formulare/"),
    ("faq_kreditove_limity",         "studium",   "Kolik kreditů musím získat za semestr/rok, abych nebyl vyloučen?",
        "https://www.utb.cz/wp-content/uploads/Studijni-a-zkusebni-rad-UTB.pdf"),
    # stipendia (4)
    ("faq_prospechove_stipendium",   "stipendia", "Jak funguje prospěchové stipendium a kolik činí?",
        "https://www.utb.cz/studenti/stipendia/prospechove-stipendium/"),
    ("faq_ubytovaci_stipendium",     "stipendia", "Jak požádat o ubytovací stipendium?",
        "https://www.utb.cz/studenti/stipendia/ubytovaci-stipendium/"),
    ("faq_socialni_stipendium",      "stipendia", "Jak požádat o sociální stipendium?",
        "https://www.utb.cz/studenti/stipendia/"),
    ("faq_vyplata_stipendii",        "stipendia", "Kdy se vyplácejí stipendia?",
        "https://www.utb.cz/studenti/stipendia/"),
    # prvaci (4)
    ("faq_prihlaseni_stag",          "prvaci",    "Jak se přihlásit do STAGu / portálu UTB?",
        "https://portal.utb.cz"),
    ("faq_predzapis",                "prvaci",    "Jak funguje předzápis předmětů?",
        "https://fai.utb.cz/studium/"),
    ("faq_isic",                     "prvaci",    "Jak získat nebo aktivovat ISIC?",
        "https://www.utb.cz/studenti/isic/"),
    ("faq_rozvrh",                   "prvaci",    "Kde najdu rozvrh a jak ho číst?",
        "https://fai.utb.cz/studium/rozvrh/"),
]
# Source URLs are best-guess — user verifies each during the post-bootstrap
# ⛔ checkpoint when filling in canonical_answer.


_PROMPT = """Přepiš tuto OTÁZKU do 6 různých variant. Každá varianta MUSÍ být otázka.
Původní otázka: {q}

Pravidla:
- Varianta 1: neformální studentská čeština
- Varianta 2: obsahuje 1-2 typické překlepy
- Varianta 3: zkrácená na maximálně 5 slov
- Varianta 4: úplně jiná formulace, stejný záměr
- Varianta 5: bez diakritiky
- Varianta 6: ještě jedna neformální varianta s jiným slovosledem

FORMÁT: 6 řádků, BEZ číslování, BEZ vysvětlení, BEZ odrážek."""


def _merge_variants(existing: list[str], generated: list[str]) -> list[str]:
    """Dedupe via _normalize_faq_query; preserve existing-first ordering."""
    seen: dict[str, str] = {}
    for v in existing:
        key = _normalize_faq_query(v)
        if key and key not in seen:
            seen[key] = v
    for v in generated:
        key = _normalize_faq_query(v)
        if key and key not in seen:
            seen[key] = v
    return list(seen.values())


def _call_ollama(question: str) -> list[str]:
    url = OLLAMA_DEFAULT_URL.replace("/api/generate", "/api/chat")
    payload = {
        "model": OLLAMA_JUDGE_MODEL_DEFAULT,
        "messages": [{"role": "user", "content": _PROMPT.format(q=question)}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.7, "num_predict": 300, "num_ctx": OLLAMA_NUM_CTX},
        "keep_alive": -1,
    }
    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    content = r.json().get("message", {}).get("content", "")
    return [ln.strip().lstrip("-*•").strip()
            for ln in content.splitlines()
            if ln.strip() and "?" in ln][:8]


def process(path: Path) -> None:
    """Fill variants for one FAQ YAML via qwen3:14b. Idempotent."""
    data = validate_payload(load_faq_yaml(path))
    if data.get("status") == "needs_verification":
        print(f"   ⚠ {path.name}: status=needs_verification, přeskakuji "
              f"(nejdřív vyplňte canonical_answer)")
        return
    generated = _call_ollama(data["canonical_question"])
    data["variants"] = _merge_variants(data.get("variants", []), generated)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    print(f"   ✅ {path.name}: {len(data['variants'])} variants")


def bootstrap() -> None:
    _FAQ_DIR.mkdir(parents=True, exist_ok=True)
    for cid, cat, question, url in _BOOTSTRAP:
        path = _FAQ_DIR / f"{cid}.yaml"
        if path.exists():
            print(f"   ⏭️  {path.name} už existuje, přeskakuji")
            continue
        stub = {
            "canonical_id": cid,
            "canonical_question": question,
            "category": cat,
            "canonical_answer": f"TBD — vyplňte ručně z {url}",
            "source_urls": [url],
            "variants": [question],  # at least one to pass validator; will be expanded
            "last_validated_at": "TBD",
            "status": "needs_verification",
            "version": 1,
        }
        path.write_text(yaml.safe_dump(stub, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
        print(f"   ✅ {path.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", action="store_true",
                    help="Create 15 minimal FAQ YAML stubs (no Ollama calls)")
    ap.add_argument("paths", nargs="*", type=Path)
    args = ap.parse_args()

    if args.bootstrap:
        bootstrap()
        return
    if not args.paths:
        ap.error("Provide --bootstrap or one or more YAML paths")
    for p in args.paths:
        process(p)


if __name__ == "__main__":
    main()
