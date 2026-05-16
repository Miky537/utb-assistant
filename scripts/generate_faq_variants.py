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
    # variant generation lives in Task C1
    raise SystemExit("variant generation lives in Task C1 — run bootstrap first")


if __name__ == "__main__":
    main()
