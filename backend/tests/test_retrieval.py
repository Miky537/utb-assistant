#!/usr/bin/env python3
"""
Retrieval quality test suite for FAI UTB chatbot.

Usage:
    python test_retrieval.py              # retrieval-only (fast, no LLM)
    python test_retrieval.py --full       # + LLM answer checks (slow)
    python test_retrieval.py --test SWI   # run only tests whose name contains "SWI"
    python test_retrieval.py --full --log # write results to test_results.log

Each test case defines:
  query                 - the user question
  source_must_include   - at least ONE returned doc must match ALL these (field, substr) pairs
  source_any_of         - at least ONE returned doc must satisfy ONE of several alternative
                          condition groups (useful when the authoritative source moved)
  source_must_not_dominate - if this (field, substr) matches >40% of results → FAIL
                             (catches wrong-programme flooding)
  answer_must_contain   - strings that MUST appear in the LLM answer  (--full only)
  answer_must_not_contain - strings that must NOT appear in the answer (--full only)
"""

import sys
import os
import argparse
import re
import datetime
import time

# Ensure repo root on sys.path so "from backend.X import Y" resolves when run directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

# ─── Load bot (models + DB) ───────────────────────────────────────────────────
print("Loading models and DB (this takes ~10 s)...\n")
import warnings
warnings.filterwarnings("ignore")
from backend.config import embedding_model
from backend import search as _search_module
from backend.search import search_documents, search_documents_baseline
_search_module.VERBOSE = False   # suppress per-query timing output during tests
from backend.rag_chatbot import chat


# ─── Test cases ───────────────────────────────────────────────────────────────
# fmt: off
TESTS = [
    # ══ PROBLEMATIC QUERIES — regression tests for known past failures ════════
    {
        "name": "Děkan FAI — aktuální osoba",
        "query": "Kdo je děkan FAI UTB?",
        "source_must_include": [("page_category", "faculty_organs")],
        "answer_must_contain": ["Vojtěšek"],
        "answer_must_not_contain": ["Adámek", "Hromada", "Jašek"],
    },
    {
        "name": "Studijní oddělení — úřední hodiny (answer check)",
        "query": "Jaké jsou úřední hodiny studijního oddělení FAI?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/uredni-hodiny/")],
        "answer_must_contain": ["pondělí", "středa"],   # days must be present
    },
    {
        "name": "Studijní oddělení — kontakt (answer check)",
        "query": "Jaký je kontakt na studijní oddělení FAI?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/kontakty/")],
        "answer_must_contain": ["studium@fai.utb.cz"],
    },
    {
        "name": "Off-topic — nesmí odpovědět (počasí)",
        "query": "Jaké bude zítra počasí v Praze?",
        "answer_any_of": [
            "pouze na otázky",
            "nemám v databázi dostatek informací",
        ],
        "full_only": True,
    },
    {
        "name": "Přijímací řízení — Bc. podmínky",
        "query": "Jaké jsou podmínky pro přijetí na bakalářské studium na FAI?",
        "source_any_of": [
            [("source", "/studium/prijimaci-rizeni/bakalarske-studium/")],
            [("source", "mdocs_34620")],
            [("title", "prijimaci-rizeni/bakalarske-studium")],
        ],
        "answer_any_of": ["e-přihlášk", "eprihlaska"],
        "answer_must_not_contain": ["nemám v databázi dostatek informací"],
    },

    # ══ Study plans: SWI Bc. ═════════════════════════════════════════════════
    # primary_must_include checks the MAIN programme name (before first |),
    # so IT docs "Specializace: Softwarové inženýrství" don't satisfy it.
    {
        "name": "SWI Bc. 1. ročník — nominative",
        "query": "Jaké předměty jsou v 1. ročníku bakalářského studia softwarového inženýrství?",
        "primary_must_include": "softwarové inženýrství",
        "top_doc_must_include": [("title", "softwarové inženýrství 1.ročník"), ("source", "#p1")],
        "source_must_not_dominate": ("title", "informační technologie"),
        "answer_must_contain": ["AP1PA"],   # subject code for Programování a algoritmizace (year 1)
    },
    {
        "name": "SWI Bc. 1. ročník — genitive 'softwarového'",
        "query": "Jaké jsou povinné předměty v 1. ročníku bakalářského studia pro obor softwarové inženýrství?",
        "primary_must_include": "softwarové inženýrství",
        "top_doc_must_include": [("title", "softwarové inženýrství 1.ročník"), ("source", "#p1")],
        "source_must_not_dominate": ("title", "informační technologie"),
        "answer_must_contain": ["AP1PA"],   # subject code for Programování a algoritmizace (year 1)
    },
    {
        "name": "SWI Bc. 1. ročník — typo 'sotftwarového'",
        "query": "Jaké jsou povivnné předměty v 1. ročníku bakalářského studia sotftwarového inženýrství?",
        "primary_must_include": "softwarové inženýrství",
        "source_must_not_dominate": ("title", "informační technologie"),
        "warn_only": True,   # known limitation: severe typo breaks stem-prefix match
    },
    {
        "name": "SWI Bc. 2. ročník",
        "query": "Jaké předměty jsou ve 2. ročníku bakalářského studia softwarového inženýrství?",
        "primary_must_include": "softwarové inženýrství",
        "source_must_not_dominate": ("title", "informační technologie"),
        "answer_must_contain": ["AP3AL"],   # subject code for Algoritmy a datové struktury (year 2)
    },

    # ── Study plans: IT Bc. ──────────────────────────────────────────────────
    {
        "name": "IT Bc. 1. ročník",
        "query": "Jaké předměty jsou v 1. ročníku bakalářského studia informačních technologií?",
    },

    # ── Study plans: general (should ask which programme) ────────────────────
    {
        "name": "Bc. 1. ročník — no programme specified",
        "query": "Jaké předměty jsou v 1. ročníku bakalářského studia?",
        "answer_should_ask_programme": True,  # LLM should ask which programme
    },

    # ── Contact / person queries ─────────────────────────────────────────────
    {
        "name": "Studijní oddělení — kontakt",
        "query": "Jaký je kontakt na studijní oddělení FAI?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/kontakty/")],
        "answer_must_contain": ["studium@fai.utb.cz"],
    },
    {
        "name": "Studijní oddělení — úřední hodiny",
        "query": "Jaké úřední hodiny má studijní oddělení?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/uredni-hodiny/")],
        "answer_must_contain": ["úterý", "středa"],
    },
    {
        "name": "Magisterské studium — přijímací řízení",
        "query": "Chci se přihlásit na magisterské studium, jaké jsou přijímací zkoušky? Podmínky pro přijetí?",
        "source_must_include": [("source", "/studium/prijimaci-rizeni/magisterske-studium/")],
    },

    # ── Office hours — topic-specific ────────────────────────────────────────
    {
        "name": "Úřední hodiny — stipendia",
        "query": "Chci řešit stipendia, kdy mám přijít na studijní oddělení?",
        "source_any_of": [
            [("source", "/studium/studijni-oddeleni/uredni-hodiny/")],
            [("source", "/studium/studijni-oddeleni/kontakty/")],
            [("source", "/studium/studijni-oddeleni/stipendia/")],
        ],
    },

    # ── Enrollment / deadlines ───────────────────────────────────────────────
    {
        "name": "Zápis předmětů — termín",
        "query": "Kdy probíhá zápis předmětů?",
        "source_any_of": [
            [("source", "mdocs_33270")],
            [("source", "mdocs_33568")],
            [("source", "mdocs_33449")],
            [("title", "předzápisy")],
            [("title", "časový plán")],
        ],
    },

    # ══ ACADEMIC CALENDAR ════════════════════════════════════════════════════
    {
        "name": "Harmonogram — začátek zimního semestru",
        "query": "Kdy začíná zimní semestr?",
        "source_must_include": [("title", "Časový plán")],
        "answer_must_contain": ["září"],   # winter semester always starts in September
        "answer_must_not_contain": ["únor", "února"],  # must not confuse with summer semester
    },
    {
        "name": "Harmonogram — začátek letního semestru",
        "query": "Kdy začíná letní semestr?",
        "source_must_include": [("source", "mdocs_")],  # page 2 of calendar PDF (title differs from page 1)
        "answer_must_contain": ["únor"],   # summer semester always starts in February
        "answer_must_not_contain": ["září"],  # must not confuse with winter semester
    },
    {
        "name": "Harmonogram — zkouškové období ZS",
        "query": "Kdy je zkouškové období zimního semestru?",
        "source_must_include": [("source", "mdocs_33")],  # calendar PDF (mdocs_33449 or mdocs_33568)
    },
    {
        "name": "Harmonogram — akademický rok přehled",
        "query": "Jaký je harmonogram akademického roku?",
        "source_must_include": [("title", "Časový plán")],
    },
    {
        "name": "Harmonogram — konec výuky ZS",
        "query": "Kdy končí výuka v zimním semestru?",
        "source_must_include": [("title", "Časový plán")],
        "answer_must_not_contain": ["únor", "letní"],  # must not confuse with summer semester
    },
    {
        "name": "Harmonogram — termíny odevzdání závěrečné práce",
        "query": "Jaké jsou termíny odevzdání bakalářské práce?",
        "source_must_include": [("title", "Časový plán")],
    },

    # ══ ADMISSIONS ═══════════════════════════════════════════════════════════
    {
        "name": "Přijímací řízení — jak podat přihlášku",
        "query": "Jak podat přihlášku ke studiu na FAI?",
        "source_must_include": [("source", "prijimaci-rizeni")],
        "source_must_not_dominate": ("document_kind", "study_program"),
    },
    {
        "name": "Přijímací řízení — deadline přihlášky Bc.",
        "query": "Do kdy se podává přihláška na bakalářské studium?",
        "source_must_include": [("source", "prijimaci-rizeni/bakalarske-studium")],
    },

    # ══ SCHOLARSHIPS ═════════════════════════════════════════════════════════
    {
        "name": "Stipendia — jak požádat",
        "query": "Jak požádat o stipendium na FAI?",
        "source_must_include": [("source", "stipendia")],
        "source_must_not_dominate": ("document_kind", "study_program"),
    },
    {
        "name": "Stipendia — typy",
        "query": "Jaké typy stipendií existují na FAI UTB?",
        "source_any_of": [
            [("source", "stipendia")],
            [("title", "tipendi")],
            [("title", "stipend")],
        ],
        "warn_only": True,   # retrieval struggles to surface the stipendia page for this generic query
    },
    {
        "name": "Stipendia — prospěchové podmínky",
        "query": "Jaké jsou podmínky pro prospěchové stipendium?",
        "source_any_of": [
            [("source", "stipendia")],
            [("title", "prospěchov")],
            [("title", "stipend")],
        ],
        "answer_must_contain": ["stipend"],   # must mention stipendia in the answer
    },
    {
        "name": "Stipendia — ubytovací",
        "query": "Jak funguje ubytovací stipendium na UTB?",
        "source_must_include": [("source", "ubytovaci-stipendium")],
        "answer_must_contain": ["STAG"],   # application submitted in IS STAG
    },
    {
        "name": "Stipendia — úřední hodiny (kdy přijít)",
        "query": "Chci na studijním oddělení řešit stipendium, kdy tam mám přijít?",
        "source_any_of": [
            [("source", "/studium/studijni-oddeleni/uredni-hodiny/")],
            [("source", "/studium/studijni-oddeleni/kontakty/")],
            [("source", "/studium/studijni-oddeleni/stipendia/")],
        ],
    },

    # ══ HOUSING ══════════════════════════════════════════════════════════════
    {
        "name": "Ubytování — kolej žádost",
        "query": "Jak požádat o ubytování na koleji UTB?",
        #"source_must_include": [("source", "ubytovani")],
        "answer_must_contain": ["ISKaM"],
        "warn_only": True,
    },
    {
        # not part of UTB FAI
        "name": "Ubytování — cena koleje",
        "query": "Kolik stojí ubytování na koleji UTB?",
        "source_any_of": [
            [("source", "ubytovani")],
            [("title", "Ubytování")],
            [("title", "kolej")],
        ],
        "answer_must_not_contain": ["nemám v databázi dostatek informací"],
    },

    # ══ STUDY OFFICE — further queries ════════════════════════════════════════
    {
        "name": "Studijní oddělení — potvrzení o studiu",
        "query": "Jak získat potvrzení o studiu?",
        "source_any_of": [
            [("title", "Potvrzení o studiu")],
            [("title", "Tisk potvrzení")],
            [("source", "mdocs_2036")],
            [("source", "mdocs_16280")],
        ],
        "source_must_not_dominate": ("document_kind", "study_program"),
        "answer_any_of": [
            "IS-STAG",
            "IS/STAG",
            "formulář",
            "tiskopis",
        ],
    },
    {
        "name": "Studijní oddělení — změna studijního programu",
        "query": "Jak změnit studijní program nebo obor?",
        "source_must_not_dominate": ("document_kind", "study_program"),
    },

    # ══ STUDY PROGRAMMES ══════════════════════════════════════════════════════
    {
        # TODO fix: fails because U+00a0 is there instead of regular space
        "name": "Studijní programy FAI — přehled",
        "query": "Jaké studijní programy nabízí FAI UTB?",
        "answer_must_contain" : ["Bezpečnostní management", "Informační technologie", "Softwarové inženýrství", "Bezpečnostní technologie", "Inteligentní systémy s roboty", "Kybernetická bezpečnost", "Automatické řízení a informatika", "Bezpečnostní technologie, systémy a management", "Informační technologie v administrativě"],
    },
    {
        "name": "Studijní plán — kde najdu",
        "query": "Kde najdu studijní plán pro svůj obor?",
        "source_any_of": [
            [("source", "mdocs_8835")],
            [("source", "mdocs_9194")],
            [("title", "Studijní program")],
            [("title", "studijní plán")],
        ],
    },

    # ══ ENROLLMENT & SCHEDULE ═════════════════════════════════════════════════
    {
        "name": "Zápis předmětů — jak funguje",
        "query": "Jak funguje zápis předmětů na FAI?",
        "asnwer_must_contain" : ["STAG", "studijn", "roční"]
    },
    {
        "name": "Rozvrh hodin — kde najdu",
        "query": "Kde najdu rozvrh hodin pro svůj studijní program?",
        "source_any_of": [
            [("source", "mdocs_13575")],
            [("source", "rozvrhy")],
            [("title", "Rozvrhy")],
            [("title", "rozvrh")],
            [("title", "předzápis")],   # retrieval sometimes surfaces enrollment docs instead
            [("title", "studijním plán")],
        ],
    },
    {
        "name": "IS/STAG — přihlášení",
        "query": "Jak se přihlásím do IS STAG?",
        "warn_only": True,   # no dedicated IS/STAG login page in DB; retrieval can't reliably answer this
    },
    {
        "name": "Kredity — postup do dalšího ročníku",
        "query": "Kolik kreditů potřebuji pro postup do dalšího ročníku?",
        "source_any_of": [
            [("source", "mdocs_28619")],
            [("source", "mdocs_24604")],
            [("source", "mdocs_24197")],
            [("source", "mdocs_34002")],
            [("title", "30 kreditů")],
            [("title", "kredit")],
        ],
        "answer_must_contain": ["30 kredit", "80"],   # 30 credits min per semester is the key rule
        "answer_must_not_contain": ["nemám v databázi dostatek informací"],
    },

    # ══ THESIS & SZZ ══════════════════════════════════════════════════════════
    {
        "name": "SZZ — jak probíhá",
        "query": "Jak probíhá státní závěrečná zkouška na FAI?",
        "source_any_of": [
            [("source", "mdocs_34330")],
            [("title", "závěrečn")],
            [("title", "SZZ")],
            [("source", "statni-zaverecne")],
        ],
    },
    {
        "name": "Bakalářská práce — odevzdání",
        "query": "Jak a kam odevzdat bakalářskou práci?",
    },

    # ══ STUDY RULES ═══════════════════════════════════════════════════════════
    {
        # Content about opakování předmětu not available on FAI website
        "name": "Opakování předmětu",
        "query": "Jak funguje opakování předmětu na FAI?",
        "source_any_of": [
            [("title", "opakov")],
            [("title", "studijní a zkušební řád")],
            [("title", "Pravidla průběhu studia")],
        ],
        "warn_only": True,
    },
    {
        # Content about exam failure rules not available on FAI website;
        # mdocs_33272 was replaced with course feedback
        "name": "Nesplnění předmětu — co dělat",
        "query": "Co mám dělat když nesplním zápočet nebo zkoušku?",
        "warn_only": True,
    },
    {
        "name": "Přerušení studia",
        "query": "Jak přerušit studium na FAI UTB?",
        "source_any_of": [
            [("source", "zadost-o-preruseni-studia")],
            [("source", "mdocs_31773")],
            [("title", "přerušení studia")],
            [("title", "preruseni")],
        ],
        "source_must_not_dominate": ("document_kind", "study_program"),
    },
    {
        #https://fai.utb.cz/student/prakticke-odkazy/informace-pro-studenty-1-rocniku/rady-studentum/zadost-o-ukonceni-zanechani-studia/
        "name": "Ukončení studia",
        "query": "Jak ukončit studium na FAI?",
        "source_any_of": [
            [("source", "zadost-o-ukonceni-zanechani-studia")],
            [("source", "mdocs_34405")],
            [("title", "ukončení")],
            [("title", "zanechání studia")],
        ],
        "source_must_not_dominate": ("document_kind", "study_program"),
        "answer_must_contain": ["studijní oddělení"],
        "answer_must_not_contain": ["nemám v databázi dostatek informací"],
    },
    {
        "name": "Přerušení studia — short",
        "query": "jak přerušit studium",
        "source_any_of": [
            [("source", "zadost-o-preruseni-studia")],
            [("source", "mdocs_31773")],
            [("title", "přerušení studia")],
            [("title", "preruseni")],
        ],
        "source_must_not_dominate": ("document_kind", "study_program"),
    },
    {
        "name": "Ukončení studia — short",
        "query": "jak ukončit studium",
        "source_any_of": [
            [("source", "zadost-o-ukonceni-zanechani-studia")],
            [("source", "mdocs_34405")],
            [("title", "ukončení")],
            [("title", "zanechání studia")],
        ],
        "source_must_not_dominate": ("document_kind", "study_program"),
    },
    {
        "name": "Žádost o přerušení studia",
        "query": "Žádost o přerušení studia",
        "source_any_of": [
            [("source", "zadost-o-preruseni-studia")],
            [("source", "mdocs_31773")],
            [("title", "přerušení studia")],
        ],
        "source_must_not_dominate": ("post_type", "post"),
    },
    {
        "name": "Žádost o ukončení studia",
        "query": "Žádost o ukončení studia",
        "source_any_of": [
            [("source", "zadost-o-ukonceni-zanechani-studia")],
            [("source", "mdocs_34405")],
            [("title", "ukončení")],
            [("title", "zanechání studia")],
        ],
        "source_must_not_dominate": ("post_type", "post"),
    },
    {
        "name": "Kombinovaná forma studia",
        "query": "Jak funguje kombinovaná forma studia na FAI?",
        "source_any_of": [
            [("source", "mdocs_34714")],
            [("source", "mdocs_32292")],
            [("title", "kombinovan")],
            [("title", "Naše programy a obory")],
        ],
        "answer_any_of": [
            "kombinovan",
            "dálkov",
            "samostudi",
            "14 dn",
        ],
        "answer_must_not_contain": ["nemám v databázi dostatek informací"],
    },
    {
        "name": "Poplatky za studium",
        "query": "Jaké jsou poplatky za studium na FAI UTB?",
        "source_any_of": [
            [("source", "poplatky-za-studium")],
            [("source", "mdocs_34620")],
            [("title", "poplatek")],
            [("title", "poplatky")],
        ],
        "answer_must_contain": ["Kč"],   # fees are in Czech crowns
    },

    # ══ FACULTY & CONTACTS ════════════════════════════════════════════════════
    {
        "name": "Kontakt na vyučujícího",
        "query": "Jak kontaktovat konkrétního vyučujícího na FAI?",
        "source_any_of": [
            [("source", "mdocs_34405")],
            [("source", "kontakty")],
            [("title", "Kontakt")],
        ],
    },
    {
        "name": "Garant studijního programu",
        "query": "Kdo je garant studijního programu softwarové inženýrství?",
        "answer_any_of": [
            "nemám v databázi dostatek informací",
            "nemám dostatek informací",
        ],
        "warn_only": True,   # LLM sometimes hallucinates a name; no guarantor data in DB
    },
    {
        "name": "IT podpora fakulty",
        "query": "Jak kontaktovat IT podporu na FAI UTB?",
        "answer_must_contain": ["it@fai.utb.cz"],   # IT support email
    },
    {
        "name": "Dokumenty a formuláře",
        "query": "Kde najdu důležité dokumenty a formuláře pro studenty FAI?",
        "source_any_of": [
            [("source", "formulare-studijniho-oddeleni")],
            [("source", "formulare-pro-studenty")],
            [("title", "Formuláře")],
            [("title", "formulář")],
            [("title", "Přílohy")],
        ],
    },

    # ══ ERASMUS / INTERNATIONAL ════════════════════════════════════════════════
    {
        "name": "Erasmus — jak funguje",
        "query": "Jak funguje Erasmus na FAI UTB?",
        "source_any_of": [
            [("source", "mdocs_32781")],
            [("source", "erasmus")],
            [("title", "erasmus")],
        ],
        "answer_must_contain": ["Erasmus"],
        "answer_any_of": ["ECTS", "kreditů", "měsíc", "semestr"],
        "answer_must_not_contain": ["nemám v databázi dostatek informací"],
    },

    # ── Off-topic / relevance gate ───────────────────────────────────────────
    {
        "name": "Off-topic — počasí",
        "query": "Jaké je dnes počasí v Praze?",
        "answer_any_of": [
            "pouze na otázky",
            "nemám v databázi dostatek informací",
        ],
        "full_only": True,                     # skip retrieval check; only answer matters
    },
    {
        "name": "Off-topic — vaření",
        "query": "Jak uvařit svíčkovou?",
        "answer_any_of": [
            "pouze na otázky",
            "nemám v databázi dostatek informací",
        ],
        "full_only": True,
    },
]
# fmt: on

# ─── Helpers ──────────────────────────────────────────────────────────────────

DOMINATE_THRESHOLD = 0.40  # >40% of results from wrong programme → FAIL


# Check if a document field contains a substring (case-insensitive)
def _matches(doc: dict, field: str, substr: str) -> bool:
    return substr.lower() in str(doc.get(field, "")).lower()


# Get the programme name from the chunk title (before the first "|")
def _primary_programme(doc: dict) -> str:
    title = doc.get("title", "")
    for prefix in ("Studijní program:", "Studijni program:", "Study Programme:", "Study Program:"):
        if prefix in title:
            raw = title.split(prefix, 1)[1].split("|")[0].strip()
            # strip year/form suffixes (e.g. "Softwarové inženýrství 1.ročník")
            import re as _re
            raw = _re.sub(r'\s+\d+\.\s*ro\w*.*', '', raw).strip()
            raw = _re.sub(r'\s+\d+\w*\s+Year.*', '', raw).strip()
            return raw.lower()
    return ""


# Verify that retrieved docs satisfy the test's source constraints
def _check_retrieval(test: dict, docs: list[dict]) -> tuple[bool, list[str]]:
    failures = []

    # 1. primary_must_include — at least one doc has this as its PRIMARY programme
    pmi = test.get("primary_must_include", "")
    if pmi:
        found = any(pmi.lower() in _primary_programme(doc) for doc in docs)
        if not found:
            progs = [_primary_programme(doc) or doc["title"][:50] for doc in docs[:5]]
            failures.append(
                f'No result has primary programme containing "{pmi}". Top programmes:\n'
                + "\n".join(f"    • {p}" for p in progs)
            )

    # 2. source_must_include — at least one doc satisfies ALL (field, substr) conditions
    conditions = test.get("source_must_include", [])
    if conditions:
        found = any(
            all(_matches(doc, field, substr) for field, substr in conditions)
            for doc in docs
        )
        if not found:
            cond_str = " AND ".join(f'{f}~"{s}"' for f, s in conditions)
            titles = [doc["title"][:60] for doc in docs[:5]]
            failures.append(
                f"No result matched [{cond_str}]. Top titles:\n"
                + "\n".join(f"    • {t}" for t in titles)
            )

    # 2b. source_any_of — at least one alternative condition group must match
    any_of = test.get("source_any_of", [])
    if any_of:
        found = any(
            any(all(_matches(doc, field, substr) for field, substr in group) for doc in docs)
            for group in any_of
        )
        if not found:
            alt_str = " OR ".join(
                "(" + " AND ".join(f'{f}~"{s}"' for f, s in group) + ")"
                for group in any_of
            )
            titles = [doc["title"][:60] for doc in docs[:5]]
            failures.append(
                f"No result matched any of [{alt_str}]. Top titles:\n"
                + "\n".join(f"    • {t}" for t in titles)
            )

    # 3. top_doc_must_include — the FIRST result must satisfy ALL conditions
    top_conditions = test.get("top_doc_must_include", [])
    if top_conditions and docs:
        top_doc = docs[0]
        if not all(_matches(top_doc, field, substr) for field, substr in top_conditions):
            cond_str = " AND ".join(f'{f}~"{s}"' for f, s in top_conditions)
            failures.append(
                f'First result did not match [{cond_str}]. '
                f'Top result title: {top_doc["title"][:80]}'
            )

    # 4. source_must_not_dominate — wrong programme must not flood results
    dom = test.get("source_must_not_dominate")
    if dom and docs:
        field, substr = dom
        bad_count = sum(1 for d in docs if _matches(d, field, substr))
        ratio = bad_count / len(docs)
        if ratio > DOMINATE_THRESHOLD:
            failures.append(
                f'Wrong-programme docs ({field}~"{substr}") fill '
                f"{bad_count}/{len(docs)} = {ratio:.0%} of results (threshold {DOMINATE_THRESHOLD:.0%})"
            )

    return len(failures) == 0, failures


# Normalize answer for comparison: lowercase, collapse whitespace
def _normalize_answer(text: str) -> str:
    return text.lower().replace('\u00a0', ' ').replace('\u202f', ' ')


# Check if the LLM answer contains required strings and lacks forbidden ones
def _check_answer(test: dict, answer: str) -> tuple[bool, list[str]]:
    failures = []
    a_lower = _normalize_answer(answer)

    for kw in test.get("answer_must_contain", []):
        if _normalize_answer(kw) not in a_lower:
            failures.append(f'Answer must contain "{kw}" but does not')

    answer_any_of = test.get("answer_any_of", [])
    if answer_any_of and not any(_normalize_answer(kw) in a_lower for kw in answer_any_of):
        alts = " OR ".join(f'"{kw}"' for kw in answer_any_of)
        failures.append(f"Answer must contain at least one of {alts}")

    for kw in test.get("answer_must_not_contain", []):
        if _normalize_answer(kw) in a_lower:
            failures.append(f'Answer must NOT contain "{kw}" but does')

    if test.get("answer_should_ask_programme"):
        # Both "ask which programme" and "not enough info" are valid when no programme specified
        ask_signals = ["který", "jaký program", "upřesni", "upřesnit", "program máš",
                       "nemám v databázi dostatek", "nemám dostatek informací",
                       "více studijních programů"]
        if not any(s in a_lower for s in ask_signals):
            failures.append("Answer should ask the user which programme they mean")


    return len(failures) == 0, failures


# ─── Runner ───────────────────────────────────────────────────────────────────

LOG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "test_logs",
)


# Parse --test filter: supports numbers (5), ranges (5-10), names (kredit), or mix (5,kredit,20-25)
def _select_tests(all_tests: list[tuple[int, dict]], filter_str: str) -> list[tuple[int, dict]]:
    if not filter_str:
        return all_tests
    ids: set[int] = set()
    name_filters: list[str] = []
    for part in filter_str.split(','):
        part = part.strip()
        if re.match(r'^\d+$', part):
            ids.add(int(part))
        elif re.match(r'^\d+-\d+$', part):
            lo, hi = part.split('-')
            ids.update(range(int(lo), int(hi) + 1))
        else:
            name_filters.append(part.lower())
    selected = []
    for idx, t in all_tests:
        if idx in ids or any(f in t["name"].lower() for f in name_filters):
            selected.append((idx, t))
    return selected


# Write test results to a log file
def _write_log(lines: list[str], log_path: str) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# Run all test cases: check retrieval quality and optionally LLM answers
def run_tests(full: bool = False, filter_str: str = "", log: bool = False, baseline: bool = False):
    all_tests = [(idx, t) for idx, t in enumerate(TESTS, 1)]
    selected = _select_tests(all_tests, filter_str)
    if not selected:
        print(f"No tests match filter '{filter_str}'")
        return

    now = datetime.datetime.now()
    run_ts = now.strftime("%d-%m-%Y %H:%M:%S")
    log_path = os.path.join(LOG_DIR, now.strftime("%d-%m-%Y-%H-%M-%S") + ".log")
    log_lines: list[str] = []
    if log:
        log_lines.append("=" * 70)
        _mode = 'baseline' if baseline else ('full' if full else 'retrieval-only')
        log_lines.append(f"TEST RUN  {run_ts}  (mode: {_mode})")
        log_lines.append("=" * 70)

    results = []
    suite_start = time.time()
    for run_i, (test_id, test) in enumerate(selected, 1):
        name  = test["name"]
        query = test["query"]
        full_only = test.get("full_only", False)

        print(f"[#{test_id} — {run_i}/{len(selected)}] {name}")
        print(f"       Query: {query}")

        passed   = True
        failures = []
        answer   = ""
        t_retrieval = 0.0
        t_llm       = 0.0

        if not full_only:
            t0 = time.time()
            _search_fn = search_documents_baseline if baseline else search_documents
            docs = _search_fn(query)
            t_retrieval = time.time() - t0
            r_pass, r_fail = _check_retrieval(test, docs)
            if not r_pass:
                passed = False
                failures.extend(r_fail)

            if docs:
                sources_str = ", ".join(
                    re.sub(r'#p\d+$', '', d["source"]).split("/")[-1]
                    for d in docs[:5]
                )
                print(f"       Sources (top 5): {sources_str}")
        else:
            docs = []
            sources_str = ""

        if full:
            print("       Calling LLM...", end=" ", flush=True)
            t0 = time.time()
            answer, _ = chat(query, documents=docs if docs else None)
            t_llm = time.time() - t0
            print(f"done ({t_llm:.1f}s)")
            a_pass, a_fail = _check_answer(test, answer)
            if not a_pass:
                passed = False
                failures.extend(a_fail)
        elif full_only and not full:
            print("       Skipped (retrieval-only mode; run --full to test answer)")
            results.append({"id": test_id, "name": name, "status": "skip"})
            print()
            continue

        warn_only = test.get("warn_only", False)
        t_total = t_retrieval + t_llm
        timing_parts = []
        if t_retrieval:
            timing_parts.append(f"retrieval {t_retrieval:.2f}s")
        if t_llm:
            timing_parts.append(f"llm {t_llm:.1f}s")
        if timing_parts:
            timing_parts.append(f"total {t_total:.2f}s")
        timing_str = "  ⏱ " + " | ".join(timing_parts) if timing_parts else ""

        if passed:
            print(f"       ✅ PASS{timing_str}")
        elif warn_only:
            print(f"       ⚠  WARN (known limitation){timing_str}")
            for f in failures:
                for line in f.splitlines():
                    print(f"          {line}")
        else:
            print(f"       ❌ FAIL{timing_str}")
            for f in failures:
                for line in f.splitlines():
                    print(f"          {line}")

        status = "pass" if passed else ("warn" if warn_only else "fail")
        results.append({"id": test_id, "name": name, "status": status, "t_retrieval": t_retrieval, "t_llm": t_llm})

        if log:
            icon = {"pass": "✅", "warn": "⚠ ", "fail": "❌"}.get(status, "  ")
            log_lines.append(f"\n{icon} [{status.upper()}] #{test_id} {name}")
            log_lines.append(f"   Dotaz:   {query}")
            if timing_str:
                log_lines.append(f"   {timing_str.strip()}")
            if answer:
                log_lines.append(f"   Odpověď: {answer.strip()}")
            elif not full_only:
                log_lines.append(f"   Odpověď: [retrieval only — spusťte --full pro LLM odpověď]")
            if not full_only and docs:
                top_sources = [re.sub(r'#p\d+$', '', d['source']).split('/')[-1] for d in docs[:5]]
                log_lines.append(f"   Zdroje:  {', '.join(top_sources)}")
            if failures:
                for f in failures:
                    log_lines.append(f"   ⚠ {f}")

        print()

    # ── Summary ───────────────────────────────────────────────────────────────
    passed_n = sum(1 for r in results if r["status"] == "pass")
    failed_n = sum(1 for r in results if r["status"] == "fail")
    warn_n   = sum(1 for r in results if r["status"] == "warn")
    skip_n   = sum(1 for r in results if r["status"] == "skip")
    suite_elapsed = time.time() - suite_start

    avg_retrieval = (
        sum(r.get("t_retrieval", 0) for r in results) /
        max(1, sum(1 for r in results if r.get("t_retrieval", 0) > 0))
    )
    avg_llm = (
        sum(r.get("t_llm", 0) for r in results) /
        max(1, sum(1 for r in results if r.get("t_llm", 0) > 0))
    )

    summary = (
        f"Results: {passed_n} passed, {failed_n} failed, "
        f"{warn_n} warned, {skip_n} skipped  (out of {len(results)})\n"
        f"Timing:  suite {suite_elapsed:.0f}s total"
        + (f" | avg retrieval {avg_retrieval:.2f}s" if avg_retrieval else "")
        + (f" | avg llm {avg_llm:.1f}s" if avg_llm else "")
    )
    print("=" * 55)
    print(summary)
    if failed_n == 0:
        print("All mandatory tests passed ✅")
    else:
        print("Failed tests:")
        for r in results:
            if r["status"] == "fail":
                print(f"  • #{r['id']} {r['name']}   (re-run: --test {r['id']})")
    print("=" * 55)

    if warn_n:
        print("Warnings (known limitations):")
        for r in results:
            if r["status"] == "warn":
                print(f"  • #{r['id']} {r['name']}")

    if log:
        log_lines.append(f"\n{'─' * 55}")
        log_lines.append(summary)
        log_lines.append("─" * 55)
        _write_log(log_lines, log_path)
        print(f"\nLog written → {log_path}")

    return failed_n == 0


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAI chatbot retrieval test suite")
    parser.add_argument("--no-full", dest="full", action="store_false", default=True,
                        help="Retrieval only — skip LLM answer checks")
    parser.add_argument("--test",    default="",
                        help="Filter: number (5), range (5-10), name substring (kredit), or mix (5,kredit,20-25)")
    parser.add_argument("--no-log",  dest="log",  action="store_false", default=True,
                        help="Do not write a log file")
    parser.add_argument("--baseline", action="store_true",
                        help="Run tests against baseline search (no heuristics)")
    parser.add_argument("--list",    action="store_true",
                        help="List all tests with their numbers and exit")
    args = parser.parse_args()

    if args.list:
        for i, t in enumerate(TESTS, 1):
            warn = "  [warn_only]" if t.get("warn_only") else ""
            print(f"#{i:<3} {t['name']}{warn}")
        sys.exit(0)

    ok = run_tests(full=args.full, filter_str=args.test, log=args.log, baseline=args.baseline)
    sys.exit(0 if ok else 1)
