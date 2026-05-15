# TODO

Live backlog. Architectural-decision history lives in [`EVAL_RESULTS.md`](EVAL_RESULTS.md); near-term and mid-term technical work is split between this file and [`Architecture.md` §14 Future work](Architecture.md#14-future-work). Items deemed strategic or research-scope live in Architecture.md; concrete maintenance items live here.

## Sprint 16 (done)

- [x] **Delete dead heuristic code in `backend/search.py`.** Sprint 16: ~700 net lines removed from `search.py`; `search_documents_rewrite` deleted; `search_documents_baseline` renamed to canonical `search_documents`; `backend/eval/rank_heuristics.py` deleted (obsolete ablation harness); `compare_variants.py` repurposed to optional `--rerank-top-n N` A/B; `print_comparison_report` rebranded heuristic/baseline → A/B (ref/variant). Verified with two parallel deletion-audit agents + smoke retrieval (canonical Děkan page surfaces top after the change).
- [x] **Drop the `_HIGH_AUTHORITY_CATEGORIES` 1.20× canonical bonus** in `backend/priors.py`. Sprint 16: bonus + `_HIGH_AUTHORITY_CATEGORIES` set removed; Core-rule cleanup. CE arbiter at pool 80 surfaces canonicals on lexical + dense match (verified by smoke).

## Sprint 17 candidates

- [ ] **html_table_group recall 62.5 → 90 %+.** Plan written: `backend/docs/plans/2026-05-15-html-table-group-recovery.md`. Per-row sibling chunks for multi-row HTML tables, mirroring the proven `pdf_table_row` pattern. Requires `CHUNK_SCHEMA_VERSION` 11 → 12 + full reindex. Decided to skip the Sprint-15-followup ablation of the Phase-2 anchor; the recovery plan repurposes the anchor (`html_table_row` variant) rather than reverting it.
- [ ] **Investigate Para CS short regression** (Sprint 15: 86.1 → 80.6, −5.5 pp). Likely cause is short queries lacking BM25 anchor tokens — see `Architecture.md` §13. Candidate structural fix: prepend a generic FAI/UTB context token in the `web_page` chunk anchor (same payload-keyed approach as `html_table_group` and `study_program`).
- [ ] **Investigate Para EN overall regression** (Sprint 15: 61.5 → 57.7, −3.8 pp). EN misspelled stays at 0 % on both H and B paths — BGE-M3 embedder weakness, not retrieval-architecture. May need a complementary lightweight EN-typo normaliser.
- [ ] **Faith date/year hallucination** (32 % of unfaithful answers per Sprint 14 Phase-A failure-mode breakdown). Candidate structural fix: time-aware payload filter that demotes `published_at` chunks referencing academic years clearly stale relative to `today()`; payload-keyed, no query keywords. Independent of html_table_group plan.

## Tech debt

- [ ] **Language detection broken for EN chunks** (audit 2026-04-25, n=50). EN-URL chunks: **24 %** have `payload.language != 'en'` (6/25); **88 %** have `detect_language(text) != 'en'` (22/25). Root cause: `text_utils.detect_language` counts every Czech-diacritic char in the 4 000-char sample and requires `english_score >= czech_score + 3`; short EN snippets with any embedded CS strings get tagged `cs`. Both signals are used downstream: `language` is read by `priors._is_en_content` (mitigated by `/en/` URL substring check) and `lemmatize_text` is hard-coded to `lang='cs'` so the BM25 lemma + weighted legs over EN content are garbage. Fix path: replace heuristic with `langdetect` / `fasttext-cld`, route `lemmatize_text` per detected language, incremental reindex of affected chunks.

## Pipeline

- [ ] Continue breaking `backend/ingest/update_pipeline.py` into smaller modules (PDF processing, web content loading, chunking orchestration, embedding loop).
- [ ] Add unit tests for `priors._compute_authority_prior` covering all payload-keyed factor paths (post_type matrix, content_kind matrix, URL depth boundary, recency curve).

## Study programmes

- [ ] Add detail-page content from the scraped programme pages (`scrape_programs.py`) into the artificial program chunks for better recall on specific questions (e.g. "what courses does Softwarové inženýrství have?").

## Sources

- [ ] At the moment, only the UTB FAI page data is indexed. That excludes Moodle (state exam info), dormitories, canteen, and the UTB-level admissions portal. Adding any of these requires designing a new scraper + payload schema; deferred until the within-domain retrieval quality stabilises.
