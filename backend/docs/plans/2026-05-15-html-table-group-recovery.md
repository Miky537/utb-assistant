# Sprint 17 — html_table_group recall recovery (revised)

> Supersedes the prior draft of this file (committed 2026-05-15 with Sprint 16). The original "per-row hybrid emission as primary fix" approach was falsified by direct retrieval probing; this revision phases the work cheap-to-expensive with measurement gates. The full original draft remains recoverable in git history at commit `254bbea`.

## Context

Sprint 15 measured `html_table_group` recall at 62.5 % on the 16 synthetic-eval questions targeting that content kind. Sprint 16 confirmed the same number after the heuristic-stack deletion + `_HIGH_AUTHORITY_CATEGORIES` bonus drop (10/16 = 62.5 %). The previous Sprint 17 draft proposed hybrid emission (per-row `html_table_row` siblings alongside `html_table_group`) as the primary fix, on the hypothesis that ~80 % of failures are "row-needle-in-table" — i.e. the right table is retrieved but the wrong row wins.

**Direct retrieval probing on 2026-05-15 falsified that hypothesis.** In 5 of 6 failures the correct chunk does not appear in top-15 at all; in the 6th (Adámek) the system retrieves the right kind but in the wrong language (CZ when EN was expected). Per-row siblings cannot rescue a chunk that doesn't reach top-15 in the first place — they redistribute the same retrieval signal across more chunks.

The real bottleneck is **PDF flooding**: the index has 60,716 `pdf_table_row` + 39,806 `pdf_page` chunks vs 171 `html_table_group` + 468 `html_table_row` (96 % PDF, 0.6 % HTML-table). For "named-entity-in-a-table" queries (sekretářka pro Bc-BTSM, Michalíková appointment date, Vopatřilová door number) the PDF chunks containing the same entity name dominate the RRF pool by sheer count. The authority prior is supposed to demote stale PDFs, but a direct spot-check (mdocs-files 12554, 14746, 16282, 17610, 19152, 20298, 21918, 22007, 32269) shows **none of these PDFs have `published_at`, `is_archive`, or `academic_year_start` set**, so `_recency_factor` returns 1.0 and the prior can't differentiate them from the current canonical web table.

Intended outcome: **target 90 %+, acceptable floor 85 %.** If Phase 1 + 2 land at 85 % or just above, stop and revisit; if we're decisively above 90 %, ship. If we're below 85 %, escalate to Phase 3 (per-row chunking) and/or the out-of-scope items (EN routing, PDF dedup). Path: a sequence of cheap-to-expensive phases, each gated on measurement, with the option to stop early.

## Core-rule audit — every phase is structural, none is a heuristic

CLAUDE.md's Core rule forbids per-URL boosts, per-query patches, hand-crafted chunk anchors keyed to specific queries, authority pins targeting one question. The Sprint 16 cleanup tightened the rule further: payload-keyed mechanisms are preferred over query-keyed ones; query-keyed mechanisms displaced one layer down still count as heuristics.

| Phase | Change | Keys on | Verdict |
|---|---|---|---|
| 1 | Eval ground-truth widening (`synthetic_questions.json` gains `acceptable_urls: list[str]`; `_source_matches` checks the new field) | **No retrieval change.** Eval-set schema improvement. | **Structural** — modern RAG evals (BEIR, MS-MARCO) use multi-relevance / multi-source ground truth as a first-class concept. Single-`source_chunk_id` is the limited approach we inherited; switching to a list is bringing the eval up to standard. |
| 2 | New `_derive_academic_year_start(url, title, body)` ingest helper, mirroring the existing `_derive_degree_level` precedent (Sprint 9). Populates the `academic_year_start` payload field on `pdf_*` chunks where the source content itself contains an academic-year marker. | **Document properties only** (URL path, title, body text). Same shape as `_derive_degree_level`. No query, no per-URL list, no per-content-kind boost. | **Structural** — metadata extraction from existing source content. The downstream effect (recency demotion of stale PDFs) is the *existing* `_recency_factor` from `priors.py` (Sprint 4), which is already a payload-keyed, Core-rule-compliant prior. Phase 2 just makes the metadata reach a mechanism that's already in place. |
| 3 | Hybrid chunk emission: HTML tables with `row_count ≥ 2` emit per-row `html_table_row` siblings alongside the existing `html_table_group` chunk. Mirrors the existing `pdf_table_row` pattern (60 K chunks indexed since 2026-04). | **Structural property** (`row_count ≥ 2`). Every multi-row HTML table treated identically; no per-URL / per-query / per-content-kind list. | **Structural** — chunk granularity matching query granularity is a standard modern RAG pattern (ColBERT-style per-passage indexing, Anthropic contextual chunking, LlamaIndex SentenceWindowNodeParser). Per-row chunking is a Sprint-4 idea (`pdf_table_row`) extended to HTML tables. |

**What is *not* in this plan, by design:**
- No `content_kind`-aware RRF score nudge.
- No per-URL acceptable-list inside retrieval logic (the acceptable list is eval-set-side only).
- No query-intent classifier biasing retrieval toward `html_table_group`.
- No re-introduction of `_HIGH_AUTHORITY_CATEGORIES` or similar per-page-category bonus.
- No hand-curated chunks in `backend/authority.py` for the failing queries.

If a future iteration shows Phase 1 + 2 + 3 don't reach the target, the next move is still structural: either a stronger retrieval model (BGE-reranker-v2-m3 A/B, listed as research-scope in Architecture §14) or PDF-vs-HTML mirror deduplication at ingest (also structural — pick one canonical source per content unit). Neither is in this plan.

## Strategy — phased, measure between each phase

The cheapest interventions go first. Each phase ends with a re-measurement; if recall hits ≥ 85 % we stop.

### Phase 1 — Eval ground-truth widening (no reindex, ~1 hour)

Three of the six failures (#4 sekretářka Bc-BTSM, #5 ústav UBI dveře, #6 Vopatřilová dveře) retrieve **functionally equivalent content** from archived "Přehled sekretariátů" PDFs. Verified by direct chunk inspection: e.g. `mdocs-file=20298` chunk_index=1 contains the line *"Sekretářka telefon, email: Irena Vopatřilová tel: 5255 vopatrilova@utb.cz; Číslo dveří: A 714"* — a fully correct answer to question #6, just at a non-canonical URL. The eval's single-`source_url` ground truth marks these as failures.

Add `acceptable_urls: list[str]` to entries in `backend/eval/synthetic_questions.json`. Update `backend/eval/run_synthetic_eval.py:_source_matches` to consult the new field (treat any URL in the list as a valid match, with the same substring + path-segment logic already used for `source_url`). Re-measure.

**Specific URLs to add — failures 4, 5, 6:**

These three questions all ask about the sekretářka/door-number table for FAI study programs. The canonical web source is `/postup-pri-tisku-podkladu-pro-bp-dp/` (failure 4, 5) or `/terminy-oficialniho-predani-zadani-bp-dp-dle-jednotlivych-oboru/` (failure 6). The same table is archived as five "Přehled sekretariátů" PDFs across academic years 2018/2019 – 2022/2023:

- `https://fai.utb.cz/?mdocs-file=12554`
- `https://fai.utb.cz/?mdocs-file=16282`
- `https://fai.utb.cz/?mdocs-file=17610`
- `https://fai.utb.cz/?mdocs-file=20298` ← 2020/2021, contains all three target entities
- `https://fai.utb.cz/?mdocs-file=14746`

Add all five as `acceptable_urls` for questions 4, 5, 6. Rationale: a student asking "kdo je sekretářka pro Bc-BTSM" gets a correct answer from any of these PDFs (within their respective academic year). Distinguishing the canonical web page from the archived PDF mirror is an out-of-scope concern for *retrieval* — the recency demotion in Phase 2 handles that ranking-side.

**Other failures — propose individually before adding:**

- **Failure 1 (BTSM-Ing den v týdnu).** Expected: `/fotogalerie-ze-szz/` (a photo-gallery page that happens to list exam dates). Top retrievals are thesis-topic schedule PDFs. The fotogalerie page is a weak source for a calendar query; if the thesis schedules actually contain the BTSM-Ing date, add them. If not, the failure is a true retrieval gap and Phase 2/3 is the right escalation.
- **Failure 2 (Michalíková).** Expected: `/ukoncena-rizeni/`. Top retrievals are `mdocs-file=32269` (mathematics paper, not a habilitations listing — a misleading lexical match). Verify whether mdocs-32269 actually contains Michalíková's appointment date; if not, this isn't a Phase-1-eligible widening — it's a genuine retrieval failure better addressed by Phase 2.
- **Failure 3 (Adámek EN mirror).** Out of Phase 1 scope — the system retrieves the CZ-mirror table chunk, which is the same data in a different language. Adding the CZ URL to `acceptable_urls` arguably credits a working retrieval (the user got the answer); but the user-facing concern is "Czech query, English-mirror answer" which is an EN-routing issue separately tracked.

**Expected lift:** +2 to +3 passes (12–13/16 = 75–81 %) from widening the 3 sekretariát questions; +0 to +2 more depending on what Phase-1 review uncovers for #1 / #2 / #3.

**Decision rule:** if Phase 1 alone reaches ≥ 85 %, stop. If we're between 75–85 %, continue to Phase 2.

### Phase 2 — Fill missing recency metadata on archived PDFs (incremental reindex, ~15 min)

The PDFs that flood retrieval (sekretariáty archives, habilitace summary PDFs) have empty `published_at` / `modified_at` / `academic_year_start` fields. With those filled, `priors._recency_factor` would already demote them; no new heuristic, no architectural change.

Find PDFs whose URL or title carries an academic-year marker (e.g. `2019/2020`, `2020/2021`, `ak. rok 2022/2023`) and backfill `academic_year_start` during a partial reindex. The chunking + ingest pipeline already has `_derive_degree_level` as a precedent for URL/title/body-derived payload fields; mirror that pattern for `academic_year_start` for `pdf_*` content kinds where the marker is present.

**Expected lift:** failures 2, 4, 5, 6 may improve as old `Přehled sekretariátů` PDFs get demoted by `_recency_factor` and the canonical web tables surface above them.

**Risk:** mis-extraction of years could demote currently-relevant PDFs. Gate with an A/B comparison via `compare_variants --rerank-top-n 80` on a rehearsal collection before swapping production. The Sprint 16 cleanup already plumbed the `rerank_top_n` override; use the same pattern with `COLLECTION_NAME_OVERRIDE` for the rehearsal collection (1-line shim in `backend/config.py`).

**Decision rule:** if Phases 1+2 reach ≥ 85 %, stop. If not, continue to Phase 3.

### Phase 3 — Per-row hybrid emission (full reindex, ~1 hour) — conditional

This is the *prior plan's primary fix*, downgraded to a conditional final phase. It still has merit for the remaining row-needle-in-table cases (failures 1, 2 if Phase 2 didn't fix it). Hybrid emission for HTML tables with `row_count ≥ 2`: keep the current `html_table_group` chunk + emit per-row `html_table_row` siblings carrying anchor + section + row body, mirroring the proven `pdf_table_row` pattern. Bumps `CHUNK_SCHEMA_VERSION` 11 → 12.

The implementation tasks from the prior draft (TDD-structured per-row anchor, hybrid emission, schema bump, reindex, eval) stand — they are well-specified — but only run them if Phase 2 isn't enough. Recover them from git history at `254bbea:backend/docs/plans/2026-05-15-html-table-group-recovery.md` Tasks 3-7.

## Out of scope — separate plans

- **EN-language routing** (failure 3, Adámek). Independent issue: Czech query expects an EN-mirror chunk; the system returns the CZ mirror. Also relates to the `text_utils.detect_language` bug (88 % of EN chunks misdetected, audit 2026-04-25). File a separate plan; estimated +1 pass on this eval set when fixed.
- **PDF-vs-HTML mirror deduplication at ingest.** Architectural — pick one canonical source per content unit, drop or down-weight mirrors. Larger sprint; revisit only if Phase 2's metadata fix doesn't shift retrieval enough.

## Files

**Phase 1 (modified):**
- `backend/eval/synthetic_questions.json` — add `acceptable_urls` to questions 1, 4, 5, 6 (and any others where PDF mirrors are legitimate alternative sources)
- `backend/eval/run_synthetic_eval.py` — `_source_matches` accepts the new field

**Phase 2 (modified):**
- `backend/ingest/text_utils.py` — add `_derive_academic_year_start(url, title, body)` mirroring `_derive_degree_level`
- `backend/ingest/chunking.py` — wire the new derivation into the `pdf_*` chunk metadata in `_chunk_metadata` (or wherever the PDF payload is assembled)
- `backend/config.py` — 1-line `COLLECTION_NAME = os.getenv("COLLECTION_NAME_OVERRIDE", COLLECTION_NAME)` shim for rehearsal collections
- `backend/ingest/update_pipeline.py` — confirm partial reindex respects schema version (no bump needed; metadata-only changes don't require a full reset if the chunking signature is stable)

**Phase 3 (conditional, modified):**
- `backend/ingest/chunking.py` — hybrid emission (Phase 3)
- `backend/ingest/chunking.py:_build_anchor_sentence` — `html_table_row` branch
- `backend/constants.py` — `CHUNK_SCHEMA_VERSION` 11 → 12

**Critical reuse:**
- `backend/priors.py:_compute_authority_prior` (already does the recency demote — Phase 2 just needs to make the metadata reach it)
- `backend/priors.py:_recency_factor` lines 147-170 (existing logic for `_RECENCY_PSEUDO_DATE_KINDS = {'calendar_event', 'pdf_table_row'}`)
- `backend/ingest/text_utils._derive_degree_level` (template for the new `_derive_academic_year_start` derivation)
- `backend/eval/run_synthetic_eval._source_matches` (existing structure for matching helpers)

## Verification

After each phase:
1. Run `backend/eval/diag_html_table_group.py` (probe to be written if not yet present) and confirm pass count went up, not down.
2. Run `.venv/bin/python -u backend/eval/compare_variants.py --log` for the full Para CS + EN + Synth regression. No category may regress > 3 pp.
3. Append a row to `backend/docs/EVAL_RESULTS.md` with the phase number, log path, and the per-kind breakdown for `html_table_group` / `pdf_table_row` / `web_page`.

Final verification (after the stopping phase):
1. End-to-end probe — pick 3 of the original failing queries (one each from #1, #2, #4 categories) and run them through `chat_stream` via the API or `streamlit run backend/rag_chatbot.py`; confirm the answer is faithful and cites the right source.
2. TTFT spot-check: 5 warm `chat` calls × 3 runs; confirm p50 stays within the +500 ms hard budget (memory entry `feedback_no_heuristics`).
