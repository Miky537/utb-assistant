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

## Ablace (heuristic path s vybranými toggly OFF)

| Datum       | Disabled (stručně)                           | Commit  | Para(H) | Para(B) | Synth(H) | Synth(B) | Log                                                              | Poznámka |
|---          |---                                           |---      |--:      |--:      |--:       |--:       |---                                                               |---       |
| 2026-04-10  | všech 27 pojmenovaných toggles OFF           | 113e561 | 84.3    | 81.4    | 74.4     | 72.5     | `test_logs/compare_ablate_ce_pipeline-h10_auth_programme-h11_auth_programme_list-h12_auth_study_rules-h13__10-04-2026-16-49-37.log` | Ověření ablace: residual gap +2.9 para / +1.9 synth → znamená nějaký ungated kód. |
| 2026-04-10  | všech 30 toggles OFF (po opravě ungated kódu)| (local) | 82.1    | 82.1    | 74.0     | 72.5     | `test_logs/compare_ablate_ce_pipeline-focus_programme-focus_studyoffice-h10_auth_programme-h11_auth_progra_10-04-2026-22-25-01.log` | **Fix:** nové toggles `focus_studyoffice`, `focus_programme`, `orgpage_injection` + h14 fallthrough používá `MAX_PER_SOURCE` dedup. Para gap plně uzavřen. Synth residual 1.5 = `h2_bm25_czech_norm` asymetrie (OFF = raw query, baseline = prepped). |

## Rank sweep (plný ablační sweep přes všechny toggles)

| Datum       | Base Para | Base Synth | Top +net heuristiky (škodí) | Bottom −net (pomáhají)            | Log                                          | Poznámka |
|---          |--:        |--:         |---                           |---                                 |---                                           |---       |
| 2026-04-10  | 86.4      | 66.7       | _běží_                       | _běží_                             | `test_logs/rank_sweep.log` + `test_logs/heuristic_ranking_partial.md` | Spuštěn sweep 30 toggles, ETA ~15h. Baseline cache: `test_logs/rank_baseline_cache.json`. |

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
