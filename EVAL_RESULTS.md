# Eval Results Tracking

Průběžný záznam výsledků retrieval evaluace pro diplomovou práci.
Aktualizuj **při každé změně**, která ovlivňuje retrieval (chunking, embedding, rerank, heuristiky, authority, BM25 norm, ...).

## Metriky

- **Para(H)** / **Para(B)** — paraphrase accuracy (140 dotazů), heuristic vs baseline path
- **Synth(H)** / **Synth(B)** — synthetic recall@15 (273 dotazů)
- **Faith** — faithfulness (330 dotazů), kvalitativní metrika (vyplň jen když se spouští)
- **Log** — relativní cesta k raw výstupu v `test_logs/`
- **Commit** — krátký hash (`git log -1 --format=%h`), na kterém eval běžel
- Čísla uváděj na 1 desetinné místo. Prázdné pole = neměřeno.

## Sloupec „Změna"

Jedna krátká věta *co* se od minula změnilo (ne *proč*, to patří do Poznámky).
Příklad: `fix: gate focus_* + orgpage_injection behind toggles`.

---

## A/B běhy (heuristic vs baseline, všechny heuristiky defaultně ON)

| Datum       | Změna                                        | Commit  | Para(H) | Para(B) | Synth(H) | Synth(B) | Log                                                              | Poznámka |
|---          |---                                           |---      |--:      |--:      |--:       |--:       |---                                                               |---       |
| 2026-04-09  | baseline před A/B frameworkem (jen full)     | 6b8dd0c | 82.1    | —       | 60.4     | —        | `test_logs/09-04-2026-12-42-00.log`                              | z memory; E5 model, před BGE-M3 |
| 2026-04-10  | BGE-M3 jako produkce                         | 113e561 | 86.4    | 81.4    | 64.8     | 72.5     | `test_logs/compare_10-04-2026-13-39-48.log`                      | **Nález:** heuristiky zlepšují para +5.0 ale kazí synth −7.7. Hlavní propady: html_table_group −29.2, html_table_row −18.8, pdf_page −15.2. |
| 2026-04-11  | **Stage A:** remove `sort_key` (delete `_candidate_sort_key`, pure CE-desc) | (stageA) | 85.7 | 82.1 | 74.0 | 72.5 | `test_logs/compare_11-04-2026-14-26-03.log` | **Nález:** para −0.7 (86.4→85.7) vs synth **+9.2** (64.8→74.0). contact_card 68.8→93.8 (+25), pdf_page 56.5→69.6 (+13.1). Synth mírně pod predikcí 75.1% (sweep) — rozdíl sedí na fallback value (-999 vs 0.0) a BGE API non-determinismus. |
| 2026-04-11  | **Stage B1:** remove h6–h13 authority injection (8 toggles + 8 loader funcs v `authority.py`) | (stageB1) | 85.7 | 82.1 | 74.4 | 72.5 | `test_logs/compare_11-04-2026-15-25-58.log` | **Nález:** přesně jak predikoval sweep — zero-impact heuristiky. Para beze změny, synth +0.4 (74.0→74.4, šum). Smazáno ~270 řádků z `authority.py` + 8 importů v `search.py`, `_authority_ids = set()` ponecháno jako no-op placeholder pro Stage B2 downstream kód. `tools/diagnose_query.py` opraveno (zdědilo po Stage A broken import `_candidate_sort_key`). |
| 2026-04-11  | **Stage B2:** remove h14/h15/h16/h17/h18/h19/h21/h22/h24/h25/h26/h31/h32 + `focus_programme` (12 toggles, ~140 řádků ze `search.py`) | (stageB2) | 85.0 | 82.1 | 74.7 | 72.5 | `test_logs/compare_11-04-2026-15-56-12.log` | **Nález:** opět zero-impact. Para −0.7 (šum, pouze kategorie `short` 84.2→78.9 = 2 queries), synth +0.3. **Timing (nové instrumentation):** heuristic synth **2174ms/q** vs baseline **1413ms/q** → ~760ms overhead/query tvořený h1+h3+h5+h20+ce_pipeline. Nejpomalejší query 10.5s (contact-side-search). Stage C sníží overhead o ~200ms (odstraní h20+h2+h4). Diversity cap je teď jen plain `MAX_PER_SOURCE`. |
| 2026-04-11  | **Stage C:** remove h2/h4/h20 + `focus_studyoffice` (4 toggles, dead `_archive_filter` v search_documents, `_focus_study_office_candidates`) | (stageC) | 84.3 | 82.1 | 74.7 | 72.5 | `test_logs/compare_11-04-2026-16-23-57.log` | **Nález:** podle plánu. Para −0.7 (short 78.9→73.7 = 2 queries, misspelled 84.8→87.9 = 1 query recovered), synth beze změny. **Timing:** heur 2189ms/q vs base 1423ms/q — beze změny, protože h2/h4/h20/focus_studyoffice se aktivují jen na úzkých query patterns, takže v průměru přes 273 dotazů je delta zanedbatelná. Zbývajících 5 heuristik: `h1_query_expansion`, `h3_contact_side_search`, `h5_admin_contact_ce`, `orgpage_injection`, `ce_pipeline`. Pokles z 30 → 5 toggles. |
| 2026-04-12  | **Contextual retrieval (pilot):** 5461 pilotních chunků s `[KONTEXT: ...]` prefixy, bez re-indexace zbytku | dc1638c | 86.4 | 77.1 | 74.7 | 71.1 | `test_logs/compare_12-04-2026-11-41-02.log` | **Nález:** pilot-only crowding-out artifact. Prefixed chunky mají embedding advantage → vytlačují non-prefixed z top-15. Baseline para regrese −5.0 (82.1→77.1) z toho 59% failů na sources BEZ prefixu (indirect crowding). Heuristic para +2.1 (CE kompenzuje). Nevalidní pro závěry — inkonsistence prefixed/non-prefixed. |
| 2026-04-13  | **Contextual retrieval (full corpus):** 41K chunků s `[KONTEXT: ...]`, plný re-index `--reset` | dc1638c | 83.6 | 80.0 | 73.6 | 73.3 | `test_logs/compare_13-04-2026-13-42-17.log` | **Nález:** crowding-out vyřešen (synth(B) 71.1→73.3), ale celkově regrese vs Stage C: para(H) −0.7, synth(H) −1.1. Heuristic dependency klesla dramaticky (synth 12.7%→1.4%). Micro-test 25 chunků: současný prompt (A) sim −0.24%, fakta (B) +1.58%, otázky (C) +1.55% — ale i lepší prompty nedosahují dostatečného zlepšení. **Závěr:** BGE-M3 hybrid search dosahuje dostatečné embedding kvality, kontextuální enrichment přináší marginální/záporný efekt (potvrzuje Snowflake 2025). Revertováno. |

## Ablace (heuristic path s vybranými toggly OFF)

| Datum       | Disabled (stručně)                           | Commit  | Para(H) | Para(B) | Synth(H) | Synth(B) | Log                                                              | Poznámka |
|---          |---                                           |---      |--:      |--:      |--:       |--:       |---                                                               |---       |
| 2026-04-10  | všech 27 pojmenovaných toggles OFF           | 113e561 | 84.3    | 81.4    | 74.4     | 72.5     | `test_logs/compare_ablate_ce_pipeline-h10_auth_programme-h11_auth_programme_list-h12_auth_study_rules-h13__10-04-2026-16-49-37.log` | Ověření ablace: residual gap +2.9 para / +1.9 synth → znamená nějaký ungated kód. |
| 2026-04-10  | všech 30 toggles OFF (po opravě ungated kódu)| (local) | 82.1    | 82.1    | 74.0     | 72.5     | `test_logs/compare_ablate_ce_pipeline-focus_programme-focus_studyoffice-h10_auth_programme-h11_auth_progra_10-04-2026-22-25-01.log` | **Fix:** nové toggles `focus_studyoffice`, `focus_programme`, `orgpage_injection` + h14 fallthrough používá `MAX_PER_SOURCE` dedup. Para gap plně uzavřen. Synth residual 1.5 = `h2_bm25_czech_norm` asymetrie (OFF = raw query, baseline = prepped). |

## Rank sweep (plný ablační sweep přes všechny toggles)

| Datum       | Base Para | Base Synth | Top +net heuristiky (škodí) | Bottom −net (pomáhají)            | Log                                          | Poznámka |
|---          |--:        |--:         |---                           |---                                 |---                                           |---       |
| 2026-04-10  | 86.4      | 66.7       | `sort_key` **+8.07** (−0.7 para / **+8.4 synth**); `ce_pipeline` +1.08; `h1_query_expansion` +0.73; `h20_subject_list` +0.73; `h2_bm25_czech_norm` +0.38 | `h5_admin_contact_ce` **−5.43** (−5.0 para / −2.9 synth); `h3_contact_side_search` −0.36; `orgpage_injection` −0.36 | **final:** `test_logs/heuristic_ranking_11-04-2026-10-50-50.md` · stdout: `test_logs/rank_sweep.log` · baseline cache: `test_logs/rank_baseline_cache.json` | **Hlavní nález:** 18 z 30 heuristik má net +0.00 (mrtvý kód na eval setu) — všechny `h6`–`h13` authority injekce, `h14_h15_h17`, `h16`, `h18`, `h19`, `h21`, `h22`, `h24`, `h25`, `h26`, `h31`, `h32`, `focus_programme`. `sort_key` jediná katastrofa (23-složkový sort tuple kde `ce_rank` je až 5. pozice, 4 strukturální penalty přebíjí CE). Spouštěno na BGE-M3 / `fai_utb_bge`, 30 toggles × (140 para + 273 synth), celkem ~15h. |

## Faithfulness (kvalitativní, běž jen občas)

| Datum       | Změna                                        | Commit  | Pass%  | Strict% | Log                                          | Poznámka |
|---          |---                                           |---      |--:     |--:      |---                                           |---       |
| 2026-04-09  | unified eval runner, 330 otázek              | 5cb37d6 | 96.1   | —       | `test_logs/faithfulness_09-04-2026-00-09-02.log` | z memory |

---

## Jak vyplnit nový řádek

1. Spusť eval: `python eval/compare_variants.py --log` (nebo `--only para` / `--only synth`).
2. Najdi nejnovější `test_logs/compare_*.log` — první dva řádky reportu obsahují číselné shrnutí obou metrik.
3. Přidej řádek do odpovídající sekce. Relativní cesta k logu, zkrácený commit hash (`git rev-parse --short HEAD`).
4. Do **Poznámky** dej: nečekané findings, delty po kategoriích (jen ty výrazné), nebo co to znamená pro následný krok.
5. Když zjistíš že starý řádek je špatně (chyba v měření), neškrtej — přidej poznámku „*viz řádek z YYYY-MM-DD, retrakce*".
