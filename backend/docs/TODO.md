# TODO

Live backlog. Architectural-decision history lives in [`EVAL_RESULTS.md`](EVAL_RESULTS.md); near-term and mid-term technical work is split between this file and [`Architecture.md` §14 Future work](Architecture.md#14-future-work). Items deemed strategic or research-scope live in Architecture.md; concrete maintenance items live here.

## Sprint 15 follow-ups

- [ ] **Delete dead heuristic code in `backend/search.py`.** Production has used `search_documents_baseline` since `22dc1a9`; the six toggles in `search_documents` (`h1_query_expansion`, `h3_contact_side_search`, `h4_admissions_side_search`, `h5_admin_contact_ce`, `h_degree_level`, `ce_pipeline`) are dead in production. Plan: repurpose `compare_variants.py` so the A/B is no longer `search_documents` vs `search_documents_baseline`, then drop ~400 lines from `search.py`.
- [ ] **Decide on Phase 2 chunking anchor.** `CHUNK_SCHEMA_VERSION=11` ships a section-named anchor for non-hours `html_table_group` chunks (see `Architecture.md` §4). With the bigger CE pool both H and B paths hit `html_table_group=62.5 %`, suggesting the anchor may be inert. Run an ablation: revert chunking + `CHUNK_SCHEMA_VERSION` 11 → 10, reindex, re-eval. Keep the anchor only if html_table_group stays at 62.5 %.
- [ ] **Drop the `_HIGH_AUTHORITY_CATEGORIES` 1.20× canonical bonus** in `backend/priors.py:207-209`. The closest thing left in `priors.py` to a per-category heuristic. With CE pool at 80 the CE arbiter already surfaces canonicals.
- [ ] **Investigate Para CS short regression** (Sprint 15: 86.1 → 80.6, −5.5 pp). Likely cause is short queries lacking BM25 anchor tokens — see `Architecture.md` §13. Candidate structural fix: prepend a generic FAI/UTB context token in the `web_page` chunk anchor (same payload-keyed approach as `html_table_group` and `study_program`).
- [ ] **Investigate Para EN overall regression** (Sprint 15: 61.5 → 57.7, −3.8 pp). EN misspelled stays at 0 % on both H and B paths — BGE-M3 embedder weakness, not retrieval-architecture. May need a complementary lightweight EN-typo normaliser.

## Tech debt

- [ ] **Language detection broken for EN chunks** (audit 2026-04-25, n=50). EN-URL chunks: **24 %** have `payload.language != 'en'` (6/25); **88 %** have `detect_language(text) != 'en'` (22/25). Root cause: `text_utils.detect_language` counts every Czech-diacritic char in the 4 000-char sample and requires `english_score >= czech_score + 3`; short EN snippets with any embedded CS strings get tagged `cs`. Both signals are used downstream: `language` is read by `priors._is_en_content` (mitigated by `/en/` URL substring check) and `lemmatize_text` is hard-coded to `lang='cs'` so the BM25 lemma + weighted legs over EN content are garbage. Fix path: replace heuristic with `langdetect` / `fasttext-cld`, route `lemmatize_text` per detected language, incremental reindex of affected chunks.

## Pipeline

- [ ] Continue breaking `backend/ingest/update_pipeline.py` into smaller modules (PDF processing, web content loading, chunking orchestration, embedding loop).
- [ ] Add unit tests for `priors._compute_authority_prior` covering all payload-keyed factor paths (post_type matrix, content_kind matrix, URL depth boundary, recency curve).

## Study programmes

- [ ] Add detail-page content from the scraped programme pages (`scrape_programs.py`) into the artificial program chunks for better recall on specific questions (e.g. "what courses does Softwarové inženýrství have?").

## Sources

- [ ] At the moment, only the UTB FAI page data is indexed. That excludes Moodle (state exam info), dormitories, canteen, and the UTB-level admissions portal. Adding any of these requires designing a new scraper + payload schema; deferred until the within-domain retrieval quality stabilises.
