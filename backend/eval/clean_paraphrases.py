#!/usr/bin/env python3
"""Remove bad paraphrases from paraphrases.json. Run once."""
import json
import os

PARA_FILE = os.path.join(os.path.dirname(__file__), "paraphrases.json")

# (test_number, variant_type) pairs to REMOVE
BAD_VARIANTS = {
    # Wrong faculty (10)
    (1, "misspelled"), (1, "rephrased"),
    (5, "informal"), (5, "short"),
    (12, "rephrased"),  # "fakulty architektury"
    (25, "misspelled"),  # "Fakultu aplikovaných umění"
    (42, "misspelled"),  # "Fakultě architektury a designu"
    (7, "misspelled"),  # topic drift to přijímací
    (8, "misspelled"),  # topic drift to přijímací
    (17, "rephrased"),  # topic drift to přijímací

    # Clearly bad (13)
    (12, "short"),   # completely different meaning
    (14, "rephrased"),  # nonsensical Czech
    (15, "misspelled"),  # lost stipendia context
    (23, "rephrased"),  # complaint not question
    (24, "misspelled"),  # lost all context
    (44, "informal"),  # transfer != suspension
    (45, "short"),   # WHEN vs HOW
    (45, "rephrased"),  # wrong faculty + not how-to
    (46, "rephrased"),  # philosophy not how-to
    (47, "misspelled"),  # nonsensical
    (48, "informal"),  # way too vague
    (52, "short"),   # přijímací formulář nonsense
    (55, "rephrased"),  # way too vague

    # Borderline trash per user (12 of 13, keeping [6] informal)
    (12, "informal"),   # WHERE not CONTACT
    (12, "misspelled"),  # adds přijímací
    (13, "informal"),   # no mention of studijní oddělení
    (15, "informal"),   # WHERE vs WHEN
    (15, "rephrased"),  # HOW to get vs WHEN to come
    (44, "misspelled"),  # odejít = ukončení
    (44, "rephrased"),  # odhlásit ambiguous
    (46, "informal"),   # končit = ukončení
    (46, "misspelled"),  # opustil = ukončení
    (47, "short"),      # weird Czech
    (48, "rephrased"),  # vague
    (55, "informal"),   # too vague

    # Topic drift to přijímací (from first pass, not in above)
    (40, "short"),   # přijímací u závěrečných zkoušek
    (49, "misspelled"),  # přijímacích
    (56, "short"),   # přijímací řízení na Erasmus
}

with open(PARA_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

before = sum(len(e["variants"]) for e in data)
removed = 0

for entry in data:
    tn = entry["test_number"]
    original = entry["variants"][:]
    entry["variants"] = [
        v for v in original
        if (tn, v["type"]) not in BAD_VARIANTS
    ]
    removed += len(original) - len(entry["variants"])

# Remove entries with no variants left
data = [e for e in data if e["variants"]]

after = sum(len(e["variants"]) for e in data)

with open(PARA_FILE, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"Before: {before} variants")
print(f"Removed: {removed} bad paraphrases")
print(f"After: {after} variants across {len(data)} tests")
