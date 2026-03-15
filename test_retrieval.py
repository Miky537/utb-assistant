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
  source_must_not_dominate - if this (field, substr) matches >40% of results → FAIL
                             (catches wrong-programme flooding)
  answer_must_contain   - strings that MUST appear in the LLM answer  (--full only)
  answer_must_not_contain - strings that must NOT appear in the answer (--full only)
"""

import sys
import argparse
import re
import datetime

# ─── Load bot (models + DB) ───────────────────────────────────────────────────
print("Loading models and DB (this takes ~10 s)...\n")
import warnings
warnings.filterwarnings("ignore")
from rag_chatbot import search_documents, chat

# ─── Test cases ───────────────────────────────────────────────────────────────
# fmt: off
TESTS = [
    # ══ PROBLEMATIC QUERIES — regression tests for known past failures ════════
    {
        "name": "Děkan FAI — aktuální osoba",
        "query": "Kdo je děkan FAI UTB?",
        "source_must_include": [("page_category", "faculty_organs")],
        "source_must_not_dominate": None,
        "answer_must_contain": ["Vojtěšek"],
        "answer_must_not_contain": ["Adámek", "Hromada", "Jašek"],
    },
    {
        "name": "Studijní oddělení — úřední hodiny (answer check)",
        "query": "Jaké jsou úřední hodiny studijního oddělení FAI?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/uredni-hodiny/")],
        "source_must_not_dominate": None,
        "answer_must_contain": ["pondělí", "středa"],   # days must be present
        "answer_must_not_contain": [],
    },
    {
        "name": "Studijní oddělení — kontakt (answer check)",
        "query": "Jaký je kontakt na studijní oddělení FAI?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/kontakty/")],
        "source_must_not_dominate": None,
        "answer_must_contain": ["studijni@fai.utb.cz"],
        "answer_must_not_contain": [],
    },
    {
        "name": "Off-topic — nesmí odpovědět (počasí)",
        "query": "Jaké bude zítra počasí v Praze?",
        "source_must_include": [],
        "source_must_not_dominate": None,
        "answer_must_contain": ["nemám"],
        "answer_must_not_contain": [],
        "full_only": True,
    },
    {
        "name": "Přijímací řízení — Bc. podmínky",
        "query": "Jaké jsou podmínky pro přijetí na bakalářské studium na FAI?",
        "source_must_include": [("source", "/studium/prijimaci-rizeni/bakalarske-studium/")],
        "source_must_not_dominate": None,
        "answer_must_contain": [],
        "answer_must_not_contain": [],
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
        "source_must_include": [],
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },
    {
        "name": "SWI Bc. 1. ročník — genitive 'softwarového'",
        "query": "Jaké jsou povinné předměty v 1. ročníku bakalářského studia pro obor softwarové inženýrství?",
        "primary_must_include": "softwarové inženýrství",
        "top_doc_must_include": [("title", "softwarové inženýrství 1.ročník"), ("source", "#p1")],
        "source_must_not_dominate": ("title", "informační technologie"),
        "source_must_include": [],
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },
    {
        "name": "SWI Bc. 1. ročník — typo 'sotftwarového'",
        "query": "Jaké jsou povivnné předměty v 1. ročníku bakalářského studia sotftwarového inženýrství?",
        "primary_must_include": "softwarové inženýrství",
        "source_must_not_dominate": ("title", "informační technologie"),
        "source_must_include": [],
        "answer_must_contain": [],
        "answer_must_not_contain": [],
        "warn_only": True,   # known limitation: severe typo breaks stem-prefix match
    },
    {
        "name": "SWI Bc. 2. ročník",
        "query": "Jaké předměty jsou ve 2. ročníku bakalářského studia softwarového inženýrství?",
        "primary_must_include": "softwarové inženýrství",
        "source_must_not_dominate": ("title", "informační technologie"),
        "source_must_include": [],
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },

    # ── Study plans: IT Bc. ──────────────────────────────────────────────────
    {
        "name": "IT Bc. 1. ročník",
        "query": "Jaké předměty jsou v 1. ročníku bakalářského studia informačních technologií?",
        "primary_must_include": "informační technologie",
        "source_must_not_dominate": None,
        "source_must_include": [],
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },

    # ── Study plans: general (should ask which programme) ────────────────────
    {
        "name": "Bc. 1. ročník — no programme specified",
        "query": "Jaké předměty jsou v 1. ročníku bakalářského studia?",
        "source_must_include": [],      # any study-plan doc is fine
        "source_must_not_dominate": None,
        "answer_must_contain": [],
        "answer_must_not_contain": [],
        "answer_should_ask_programme": True,  # LLM should ask which programme
    },

    # ── Contact / person queries ─────────────────────────────────────────────
    {
        "name": "Studijní oddělení — kontakt",
        "query": "Jaký je kontakt na studijní oddělení FAI?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/kontakty/")],
        "source_must_not_dominate": None,
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },
    {
        "name": "Studijní oddělení — úřední hodiny",
        "query": "Jaké úřední hodiny má studijní oddělení?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/uredni-hodiny/")],
        "source_must_not_dominate": None,
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },
    {
        "name": "Magisterské studium — přijímací řízení",
        "query": "Chci se přihlásit na magisterské studium, jaké jsou přijímací zkoušky? Podmínky pro přijetí?",
        "source_must_include": [("source", "/studium/prijimaci-rizeni/magisterske-studium/")],
        "source_must_not_dominate": None,
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },

    # ── Office hours — topic-specific ────────────────────────────────────────
    {
        "name": "Úřední hodiny — stipendia",
        "query": "Chci řešit stipendia, kdy mám přijít na studijní oddělení?",
        "source_must_include": [("source", "/studium/studijni-oddeleni/uredni-hodiny/")],
        "source_must_not_dominate": None,
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },

    # ── Enrollment / deadlines ───────────────────────────────────────────────
    {
        "name": "Zápis předmětů — termín",
        "query": "Kdy probíhá zápis předmětů?",
        "source_must_include": [],
        "source_must_not_dominate": ("title", "softwarové inženýrství"),
        "answer_must_contain": [],
        "answer_must_not_contain": [],
    },

    # ── Off-topic / relevance gate ───────────────────────────────────────────
    {
        "name": "Off-topic — počasí",
        "query": "Jaké je dnes počasí v Praze?",
        "source_must_include": [],
        "source_must_not_dominate": None,
        "answer_must_contain": ["nemám"],      # "nemám dostatek informací"
        "answer_must_not_contain": [],
        "full_only": True,                     # skip retrieval check; only answer matters
    },
    {
        "name": "Off-topic — vaření",
        "query": "Jak uvařit svíčkovou?",
        "source_must_include": [],
        "source_must_not_dominate": None,
        "answer_must_contain": ["nemám"],
        "answer_must_not_contain": [],
        "full_only": True,
    },
]
# fmt: on

# ─── Helpers ──────────────────────────────────────────────────────────────────

DOMINATE_THRESHOLD = 0.40  # >40% of results from wrong programme → FAIL


def _matches(doc: dict, field: str, substr: str) -> bool:
    return substr.lower() in str(doc.get(field, "")).lower()


def _primary_programme(doc: dict) -> str:
    """Return the primary study programme name (text before first '|' after 'Studijní program:')."""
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


def _check_retrieval(test: dict, docs: list[dict]) -> tuple[bool, list[str]]:
    """Returns (passed, list_of_failure_messages)."""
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


def _check_answer(test: dict, answer: str) -> tuple[bool, list[str]]:
    failures = []
    a_lower = answer.lower()

    for kw in test.get("answer_must_contain", []):
        if kw.lower() not in a_lower:
            failures.append(f'Answer must contain "{kw}" but does not')

    for kw in test.get("answer_must_not_contain", []):
        if kw.lower() in a_lower:
            failures.append(f'Answer must NOT contain "{kw}" but does')

    if test.get("answer_should_ask_programme"):
        ask_signals = ["který", "jaký program", "upřesni", "upřesnit", "program máš"]
        if not any(s in a_lower for s in ask_signals):
            failures.append("Answer should ask the user which programme they mean")

    return len(failures) == 0, failures


# ─── Runner ───────────────────────────────────────────────────────────────────

LOG_FILE = "test_results.log"


def _write_log(lines: list[str]) -> None:
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_tests(full: bool = False, filter_str: str = "", log: bool = False):
    selected = [t for t in TESTS if filter_str.lower() in t["name"].lower()]
    if not selected:
        print(f"No tests match filter '{filter_str}'")
        return

    run_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_lines: list[str] = []
    if log:
        log_lines.append("=" * 70)
        log_lines.append(f"TEST RUN  {run_ts}  (mode: {'full' if full else 'retrieval-only'})")
        log_lines.append("=" * 70)

    results = []
    for i, test in enumerate(selected, 1):
        name  = test["name"]
        query = test["query"]
        full_only = test.get("full_only", False)

        print(f"[{i}/{len(selected)}] {name}")
        print(f"       Query: {query}")

        passed   = True
        failures = []
        answer   = ""

        if not full_only:
            docs = search_documents(query)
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

        if full and (test.get("answer_must_contain") or test.get("answer_must_not_contain") or test.get("answer_should_ask_programme")):
            print("       Calling LLM...", end=" ", flush=True)
            answer, _ = chat(query)
            print("done")
            a_pass, a_fail = _check_answer(test, answer)
            if not a_pass:
                passed = False
                failures.extend(a_fail)
        elif full_only and not full:
            print("       Skipped (retrieval-only mode; run --full to test answer)")
            results.append({"name": name, "status": "skip"})
            print()
            continue

        warn_only = test.get("warn_only", False)
        if passed:
            print("       ✅ PASS")
        elif warn_only:
            print("       ⚠  WARN (known limitation)")
            for f in failures:
                for line in f.splitlines():
                    print(f"          {line}")
        else:
            print("       ❌ FAIL")
            for f in failures:
                for line in f.splitlines():
                    print(f"          {line}")

        status = "pass" if passed else ("warn" if warn_only else "fail")
        results.append({"name": name, "status": status})

        if log:
            icon = {"pass": "✅", "warn": "⚠ ", "fail": "❌"}.get(status, "  ")
            log_lines.append(f"\n{icon} [{status.upper()}] {name}")
            log_lines.append(f"   Dotaz:   {query}")
            if answer:
                log_lines.append(f"   Odpověď: {answer.strip()}")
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

    summary = (
        f"Results: {passed_n} passed, {failed_n} failed, "
        f"{warn_n} warned, {skip_n} skipped  (out of {len(results)})"
    )
    print("=" * 55)
    print(summary)
    if failed_n == 0:
        print("All mandatory tests passed ✅")
    else:
        print("Failed tests:")
        for r in results:
            if r["status"] == "fail":
                print(f"  • {r['name']}")
    print("=" * 55)

    if warn_n:
        print("Warnings (known limitations):")
        for r in results:
            if r["status"] == "warn":
                print(f"  • {r['name']}")

    if log:
        log_lines.append(f"\n{'─' * 55}")
        log_lines.append(summary)
        log_lines.append("─" * 55)
        _write_log(log_lines)
        print(f"\nLog appended → {LOG_FILE}")

    return failed_n == 0


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAI chatbot retrieval test suite")
    parser.add_argument("--full",   action="store_true", help="Also call LLM and check answer content")
    parser.add_argument("--test",   default="",          help="Run only tests whose name contains this string")
    parser.add_argument("--log",    action="store_true", help=f"Append results to {LOG_FILE}")
    args = parser.parse_args()

    ok = run_tests(full=args.full, filter_str=args.test, log=args.log)
    sys.exit(0 if ok else 1)
