#!/usr/bin/env python3
"""
Generate Czech paraphrase variants of existing test queries via Ollama.
Run once, review output manually, then use run_paraphrase_eval.py to evaluate.

Usage:
    python eval/generate_paraphrases.py              # generate all
    python eval/generate_paraphrases.py --test 5     # generate for test #5 only
    python eval/generate_paraphrases.py --dry-run    # print prompts without calling LLM
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests
from backend.tests.test_retrieval import TESTS
from backend.config import OLLAMA_URL, OLLAMA_MODEL

OLLAMA_CHAT_URL = OLLAMA_URL.replace("/api/generate", "/api/chat")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "paraphrases.json")

PROMPT_TEMPLATE = """Přepiš tuto OTÁZKU do 4 různých variant. Každá varianta MUSÍ být otázka (končí otazníkem).

Původní otázka: {query}

Pravidla:
- Varianta 1: neformální studentská čeština ("Hele, jak...", "Čau, kde...")
- Varianta 2: obsahuje 1-2 překlepy (např. "přijímčí" místo "přijímací")
- Varianta 3: zkrácená na max 5 slov, ale stále otázka
- Varianta 4: úplně jiná formulace, stejný záměr

FORMÁT: přesně 4 řádky, každý řádek je otázka končící "?", BEZ číslování, BEZ názvů variant, BEZ vysvětlení.

Příklad pro "Kdy začíná zimní semestr?":
Hele, kdy to startuje ten zimák?
Kdy začíná zímní semsetr?
Začátek zimního semestru?
Od jakého data probíhá výuka v zimním období?"""

VARIANT_TYPES = ["informal", "misspelled", "short", "rephrased"]


def generate_variants(query: str, dry_run: bool = False) -> list[dict]:
    prompt = PROMPT_TEMPLATE.format(query=query)

    if dry_run:
        print(f"  [DRY RUN] Would send prompt for: {query[:60]}")
        return [{"type": t, "query": f"[placeholder for {t}]"} for t in VARIANT_TYPES]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.7, "num_predict": 200},
    }

    try:
        resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=30)
        resp.raise_for_status()
        text = resp.json()["message"]["content"].strip()
    except Exception as e:
        print(f"  ERROR: {e}")
        return []

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # Strip leading numbering, labels, and prefixes
    cleaned = []
    for line in lines:
        # Strip numbering
        for prefix in ("1.", "2.", "3.", "4.", "1)", "2)", "3)", "4)", "- ", "* "):
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        # Strip variant type labels (e.g. "NEFORMÁLNÍ:", "Varianta 1:")
        for label in ("NEFORMÁLNÍ:", "CHYBY:", "KRÁTKÁ:", "PŘEFORMULOVANÁ:",
                       "NEFORMÁLNÍ -", "CHYBY -", "KRÁTKÁ -", "PŘEFORMULOVANÁ -",
                       "Varianta 1:", "Varianta 2:", "Varianta 3:", "Varianta 4:"):
            if line.upper().startswith(label.upper()):
                line = line[len(label):].strip()
                break
        # Only keep lines that look like questions (contain ?)
        if line and "?" in line:
            cleaned.append(line)

    variants = []
    for i, vtype in enumerate(VARIANT_TYPES):
        if i < len(cleaned):
            variants.append({"type": vtype, "query": cleaned[i]})
        else:
            print(f"  WARNING: only {len(cleaned)} lines returned, expected 4")
            break

    return variants


def extract_retrieval_assertions(test: dict) -> dict:
    """Extract only retrieval-related assertions from a test definition."""
    assertions = {}
    for key in ("source_must_include", "source_any_of", "top_doc_must_include",
                "primary_must_include", "source_must_not_dominate"):
        if key in test:
            assertions[key] = test[key]
    return assertions


def main():
    parser = argparse.ArgumentParser(description="Generate paraphrase variants of test queries")
    parser.add_argument("--test", "-t", type=int, help="Generate for a single test number only")
    parser.add_argument("--dry-run", action="store_true", help="Print prompts without calling LLM")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Number of parallel Ollama requests (default: 1, try 3-5)")
    args = parser.parse_args()

    # Filter tests that have retrieval assertions (skip full_only / off-topic tests)
    eligible = []
    for i, test in enumerate(TESTS):
        if test.get("full_only"):
            continue
        assertions = extract_retrieval_assertions(test)
        if not assertions:
            continue
        eligible.append((i + 1, test, assertions))

    if args.test:
        eligible = [(num, t, a) for num, t, a in eligible if num == args.test]
        if not eligible:
            print(f"Test #{args.test} not found or has no retrieval assertions")
            sys.exit(1)

    print(f"Generating paraphrases for {len(eligible)} tests...")
    results = []

    def _gen_one(item):
        num, test, assertions = item
        variants = generate_variants(test["query"], dry_run=args.dry_run)
        return num, test, assertions, variants

    n_workers = max(1, args.parallel)
    if n_workers == 1:
        for num, test, assertions in eligible:
            print(f"\n[{num}/{len(TESTS)}] {test['name']}")
            print(f"  Original: {test['query']}")
            variants = generate_variants(test["query"], dry_run=args.dry_run)
            for v in variants:
                print(f"  {v['type']:12s}: {v['query']}")
            results.append({
                "test_number": num, "test_name": test["name"],
                "original_query": test["query"],
                "variants": variants, "assertions": assertions,
            })
            if not args.dry_run:
                time.sleep(0.5)
    else:
        print(f"Using {n_workers} parallel workers")
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_gen_one, item): item for item in eligible}
            for future in as_completed(futures):
                num, test, assertions, variants = future.result()
                print(f"\n[{num}/{len(TESTS)}] {test['name']}")
                print(f"  Original: {test['query']}")
                for v in variants:
                    print(f"  {v['type']:12s}: {v['query']}")
                results.append({
                    "test_number": num, "test_name": test["name"],
                    "original_query": test["query"],
                    "variants": variants, "assertions": assertions,
                })
        # Sort by test number for deterministic output
        results.sort(key=lambda r: r["test_number"])

    if not args.dry_run:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nSaved {len(results)} tests with {sum(len(r['variants']) for r in results)} variants to {OUTPUT_FILE}")
    else:
        print(f"\n[DRY RUN] Would generate for {len(results)} tests")


if __name__ == "__main__":
    main()
