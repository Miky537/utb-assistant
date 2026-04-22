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
| 2026-04-17  | **Backend/frontend split (refactor only, žádná změna retrieval logiky)** | 5e3cb18 | 86.3 | 83.2 | 73.3 | 69.0 | `test_logs/compare_17-04-2026-19-39-45.log` | Regression check po přesunu kódu do `backend/` + `frontend/` s absolutními importy. 3/4 metriky exact match vs pre-refactor baseline (86.3/83.2/71.7/69.0). Synth(H) +1.6 pp ≈ 3 queries na 187 — nad ±0.5 pp tolerancí ale pozitivní delta, ostatní 3 metriky na desetinu přesně → systémová chyba v pipeline vyloučena, rozdíl přičítán BGE API non-determinismu. |
| 2026-04-22  | **fix(retrieval):** prevent Ollama timeout from poisoning lru_cache + add observability | a6e7de4 | 86.3 | 82.5 | 71.1 | 67.8 | `test_logs/compare_22-04-2026-18-10-25.log` | Regression check po fixu `intent.py` (split `_expand_query_ok` / `_rewrite_query_ok` — bare `except:pass` fallback už nezamoří lru_cache; `keep_alive=-1` na všech Ollama calls, timeouts 5/8 → 60/60 s). 3/4 metriky v rámci ±1 pp od 2026-04-17 refactor baseline (86.3/83.2/73.3/69.0). Synth(H) 73.3→71.1 = −2.2 pp, to je na hraně šumu (+0/−0.6 předtím mezi běhy) ale všechny sample failures jsou pre-existing (dominance IT nad SWI, studijní oddělení URL). Faithfulness live nespuštěn (bug `run_faithfulness_eval.py:174` `from test_retrieval import TESTS` — opraveno v tomto commitu). |
| 2026-04-22  | **fix(ollama):** unify num_ctx across all calls + chat pipeline observability | 642f480 | 86.3 | 83.2 | 71.1 | 67.4 | `test_logs/compare_22-04-2026-20-16-09.log` | KV cache fix: warmup + intent.py posílaly Ollama bez `num_ctx` → model loaded s default ctx=4096, první `/chat` s `num_ctx=8192` triggeroval realokaci KV cache (desítky s zpoždění). Nová konstanta `OLLAMA_NUM_CTX=8192` sjednocuje všechny call sites. Ověřeno: `ollama ps` CONTEXT=8192 ihned po warmupu (dřív 4096 → 8192 po prvním request), warmup TTFT 53s → 14s, první user TTFT z 30s+ na **8.8s**. Všechny 4 metriky shoda s předchozím 642f480 baseline ±0.5 pp (para(B) +0.7, synth(B) −0.4 — šum). Přidán structured INFO log `fai_chat_api.chat` v `chat_stream` + `_reformulate_followup` + DEBUG `_build_chat_payload` pro budoucí diagnostiku history-induced halucinací (Bug 1 2026-04-22 plán, bez repra). Env `FAI_LOG_FULL_PROMPT=1` dočasně dumpne plný messages array. |
| 2026-04-22  | **ingest:** URL breadcrumb + CS slug mapping + title enrichment v prefixu web chunků; plný reindex | (ingest) | 87.8 | 83.2 | 69.0 | 64.7 | `test_logs/compare_22-04-2026-22-34-38.log` | **Trade-off fix** — chunky webových stránek teď mají v prefixu (a) `Cesta: studium / studijní oddělení / úřední hodiny` (URL breadcrumb s CS diakritikou přes curated slug mapu), (b) pro generic ≤3-word titles parent scope (`Úřední hodiny` → `Úřední hodiny — studijní oddělení`). Motivace: stránka `/studium/studijni-oddeleni/uredni-hodiny/` měla title jen `Úřední hodiny` a dense embedder ji nedokázal odlišit od desítek jiných stránek se stejným labelem → formální dotaz „Jaké jsou úřední hodiny studijního oddělení?" vracel canonical URL až na pozici 5 (nebo mimo top-5). **Výsledek:** formální canonical pozice 5 → **pozice 1** (top-1 CE score 0.30 → 0.58, +92 %). Para(H) 86.3 → **87.8** (+1.5 pp; informal +5.4, misspelled +6.7, rephrased +3.6, short +2.8). **Ale:** Synth(H) 71.1 → **69.0** (−2.1 pp) a Synth(B) 67.4 → **64.7** (−2.7 pp) — změna prefixu přemapovala embedding space, některé synthetic queries (auto-generované z chunk-source párů) přestaly trefovat své původní "lucky" source. Pro diplomku je para(H) klíčovější metrika (reálné studentské reformulace/překlepy) než synth (exact source recall), takže změna je zachována — ale **synth regrese je dokumentovaná**, budoucí prefix tweaky by ji měly monitorovat. Neformální dotazy typu „Kdy má otevřeno studijní?" stále selhávají (aktuality `Provoz Studijního oddělení o prázdninách` mají strukturálně silnější keyword match) — pre-existing known limitation, ne regrese. |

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
| 2026-04-09  | unified eval runner, 330 otázek              | 5cb37d6 | 96.1   | —       | `test_logs/faithfulness_09-04-2026-00-09-02.log` | z memory; self-judge llama3.1:8b, answer[:500] truncation — inflated |
| 2026-04-16  | cross-judge qwen3:14b, ctx 8K→30K, Zdroje strip, full answer, judge prompt calibration, system prompt rule 9, year-aware initial ranking | cb28cbb | 80.8 | 71.2 | `eval/faithfulness_results_verification_60q.json` | 60q vzorek (52 evaluated, 8 skipped). Před: 96.1% self-judge (inflated answer[:500] + same-model bias). Po: 71.2% strict / 80.8% F+P s nezávislým qwen3:14b judge. 6/7 cílených fixů úspěšných (#5,#8,#10,#13,#31,#50 opraveny; #20 harmonogram stále fail — 2025/2026 calendar chunky neprocházejí RRF). Hlavní zdroj unfaithful: LLM hallucination (fabricated URLs, doplňování mimo kontext). |
| 2026-04-22  | po fix(retrieval) — Ollama keep_alive=-1 + split lru_cache + timeouts 5/8→60/60 | a6e7de4 | 92.7 | 88.2 | `test_logs/full_eval_22-04-2026-18-17-45.log` | Full n=245 (curated 58 + para 50 + synth 137). Pass% = (faithful+partial)/total = 92.7; Strict% = faithful/total = 88.2. Baseline 2026-04-17 compare_models qwen3:14b na n=245 byl 91.0 % — rozdíl −2.8 pp strict je na hraně šumu LLM judge. Nejslabší kategorie: pdf_page 73.9 %, curated 82.8 %, calendar_event 85.7 %. Sample unfaithfulness je LLM halucinace (např. test #20 harmonogram — zmiňuje léta která v kontextu nejsou), nejde o nové fail módy po intent.py změnách. Observační log `fai_chat_api.retrieval` nově dostupný v journal pro diff při budoucích driftech. |

---

## Revize eval setu (2026-04-14)

Z původních 140 parafráze-variant bylo po manuální revizi odstraněno 9 a přeformulováno 5 (výsledek: 131 variant).
Hlavní důvody: nereálné překlepy měnící intent dotazu („přijímčí" nahrazeno reálnými překlepy), varianty ptající se na jiný fakt než originál.

Z původních 273 automaticky generovaných syntetických dotazů bylo po manuální revizi vyřazeno 86 dotazů:
nekoherentní formulace (24), irelevantní pro cílovou skupinu studentů — specifické publikace, ISSN, úřední deska, osobní údaje (59), duplicity (3).
Historické dotazy na starší akademické roky (13) byly zachovány jako samostatná kategorie (`"category": "historical"`) pro ověření retrieval z archivních dokumentů.
Výsledek: 187 syntetických dotazů (174 aktuálních + 13 historických).

**Všechny eval běhy od tohoto data používají revidovaný dataset (131 para / 187 synth).**

---

## Jak vyplnit nový řádek

1. Spusť eval: `python backend/eval/compare_variants.py --log` (nebo `--only para` / `--only synth`).
2. Najdi nejnovější `test_logs/compare_*.log` — první dva řádky reportu obsahují číselné shrnutí obou metrik.
3. Přidej řádek do odpovídající sekce. Relativní cesta k logu, zkrácený commit hash (`git rev-parse --short HEAD`).
4. Do **Poznámky** dej: nečekané findings, delty po kategoriích (jen ty výrazné), nebo co to znamená pro následný krok.
5. Když zjistíš že starý řádek je špatně (chyba v měření), neškrtej — přidej poznámku „*viz řádek z YYYY-MM-DD, retrakce*".

## Model comparison (LLM swap, retrieval constant)

Judge: qwen3:14b (zvolen pro nejlepší porozumění češtině).
Sloupce: **Faith%** = reportováno run scriptem (judge auto-značí každý refusal/„nemám info" jako `faithful`); **Faith%(adj)** = `(faithful − refusals) / (total − refusals)` — odečítá **refusal-bias** a porovnává jen reálně zodpovězené dotazy. **Ref%** = podíl odpovědí, kde model odmítl odpovědět („Na tuto otázku nemám v databázi dostatek informací" apod., n=245).

| Datum       | Model                | Para(H) | Para(B) | Synth(H) | Synth(B) | Faith%  | Faith%(adj) | Ref%   | Log                | Poznámka |
|---          |---                   |--:      |--:      |--:       |--:       |--:      |--:          |--:     |---                 |---       |
| 2026-04-16  | llama3.1:8b          |    86.3 |       — |     71.7 |        — |       — |           — |      — | `test_logs\compare_llama3.1_8b_16-04-2026-18-25-01.log` | |
| 2026-04-17  | llama3.1:8b          |    85.5 |       — |     71.7 |        — |    81.2 |        79.6 |    7.8 | `test_logs\compare_llama3.1_8b_17-04-2026-14-06-24.log` | Současný produkční default. Refusal rate nejnižší ze všech, takže reportované Faith% je téměř identické s adjusted (-1.6 pp). |
| 2026-04-17  | gemma3:4b            |    86.3 |       — |     72.2 |        — |    79.6 |        76.3 |   13.9 | `test_logs\compare_gemma3_4b_17-04-2026-14-39-59.log` | Nejrychlejší (t_llm 1.24s), ale nejvyšší podíl unfaithful (16.3 %). Adjusted Faith −3.3 pp pod llama 8B. |
| 2026-04-17  | qwen3.5:4b           |    87.0 |       — |     71.7 |        — |    86.1 |        80.7 |   28.2 | `test_logs\compare_qwen3.5_4b_17-04-2026-15-11-53.log` | **Reportované Faith inflated** — 28 % otázek odmítl odpovědět (nejvíce ze všech 5 modelů, 3.6× víc než llama). Po očištění klesá na 80.7 %, jen +1.1 pp nad llama 8B. Vysoká refusal rate je sama o sobě UX problém. |
| 2026-04-17  | phi4-mini:latest     |    86.3 |       — |     71.1 |        — |    61.2 |        57.8 |    8.2 | `test_logs\compare_phi4-mini_latest_17-04-2026-15-46-09.log` | **Vyřadit** — 30.6 % unfaithful, adjusted 57.8 %. Nepoužitelný i přes nízkou refusal rate. |
| 2026-04-17  | qwen3:14b            |    85.5 |       — |     71.7 |        — |    91.0 |        89.1 |   18.0 | `test_logs\compare_qwen3_14b_17-04-2026-16-19-58.log` | **Jasný vítěz na faithfulness** (+9.5 pp adj. nad llama 8B). 1.75× pomalejší (t_llm 2.74 s vs 1.56 s). Refusal rate střední (18 %). |

**Nález refusal-bias (2026-04-17):** Faithfulness judge automaticky značí každou „odmítavou" odpověď (model říká „nemám info") jako `faithful` s reasonem *„Odmítnutí/upřesnění → automaticky faithful"*. To je metodologicky obhajitelné (refusal není halucinace), ale zkresluje cross-model srovnání, protože **modely se výrazně liší v ochotě odpovídat**: refusal rate sahá od 7.8 % (llama 8B) do 28.2 % (qwen3.5:4b). Adjusted sloupec očišťuje tuto bias — dva modely s identickou kvalitou na zodpovězených otázkách můžou mít rozdíl v reportovaném Faith% jen kvůli rozdílné citlivosti k „nevím". Pro thesis používej primárně **Faith%(adj)** + Ref% jako oddělenou metriku UX.
