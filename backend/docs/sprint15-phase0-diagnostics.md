# Sprint 15 Phase 0 — Diagnostics report

## Purpose

The Sprint 15 plan (`~/.claude/plans/mighty-sniffing-wolf.md`) defined three retrieval-improvement phases with named hypotheses. Phase 0 was a hard prerequisite read-only diagnostic gate, intended to validate each hypothesis against per-query data before any code change.

Result: **two of three hypotheses are refuted by the data; one is partially supported.** Sprint 15 has been revised before execution. This document is the artifact of that decision.

## Tasks executed

| Task | Subject | Log |
|---|---|---|
| 0.1 | Informal Para CS regression decomposition | `test_logs/sprint15_phase0_task01_para_informal.log` |
| 0.2 | Synth html_table_group failure root-cause | `test_logs/sprint15_phase0_task02_html_table_group_v2.log` |
| 0.3 | `_query_asks_program_list` precision/recall probe | `test_logs/sprint15_phase0_task03_program_list_pr.log` |
| 0.4 | h4 admissions side-search firing audit | `test_logs/sprint15_phase0_task04_h4_audit.log` |

Diagnostic scripts (untracked per existing `tools_diag_*.py` convention): `tools_diag_para_informal.py`.

## Task 0.1 — Informal Para CS regression decomposition

37 CZ informal paraphrase queries × {heuristic, baseline} retrieval paths, graded with the same `check_retrieval()` the eval uses. Captured every case where baseline passes and heuristic fails (the "baseline-only failures" the compare log shows samples of).

**Result: 6 H<B failures** (heuristic misses what baseline gets). Failed-assertion breakdown:

| Failed assertion | Count | Share |
|---|---|---|
| `source_any_of` (canonical doc not in result list) | 4 | 67% |
| `source_must_not_dominate` | 1 | 17% |
| `source_must_include` | 1 | 17% |

**Phase 1 hypothesis was: ≥60% of H<B failures show `source_must_not_dominate=study_program` breach.** Measured: 0/6 = 0%. **REFUTED.**

The one dominance breach is on `title~"informační technologie"` (test #9 SWI 2. ročník — IT-program PDFs dominate when query asks about SWI). This is a Sprint-9 degree/programme discrimination issue, not the study_program issue Phase 1 targeted.

**Real dominant pattern across the 6 H<B failures:** admissions-page (`page_category='admissions'`) flooding of top-20. Concrete examples:

- **test #32** "Hele, jak se dostane potvrzení o studiu?" — 8 of top-10 are admissions pages (`prijimaci-rizeni/{bachelors,masters,doctoral}/`). Baseline returns the canonical `mdocs_2036` PDF at top-1.
- **test #49** "Hele, jak ukončit studium?" — 10 of top-10 are admissions pages. Baseline returns `study_office` canonical pages.
- **test #31** "Hele, kolik stojí kolej na UTB?" — 4 of top-10 are admissions pages.

These queries contain *no* admissions intent tokens (`prijim`, `uchazec`, `prijeti`) — `_query_targets_admissions` returns False on all of them (verified in Task 0.4). The admissions pages surface via the **authority prior** (`backend/priors.py:_compute_authority_prior`) which gives `page_category='admissions'` chunks a high prior, amplified across dense + sparse + RRF.

## Task 0.2 — Synth html_table_group failure root-cause

16 html_table_group questions × heuristic search. For each failure, checked whether the canonical chunk appears in top-50 (deeper than the eval's effective top-20). With reranker functioning correctly (after force-evicting residual `qwen3:8b` from VRAM to clear OOM on the diagnostic's own reranker instance):

| Result | Count | Phase 2 reach |
|---|---|---|
| Pass in top-20 | 6/16 (38%) | n/a — already passing |
| Fail / canonical in 21-50 | 3/16 | **Phase 2 anchor fix can lift these into top-20** |
| Deep miss (canonical not in top-50 either) | 7/16 | **Phase 2 cannot help — recall problem** |

**Phase 2 hypothesis (anchor weakness ⇒ canonical in pool but ranked low):** measured 30% in-50-pruned-to-20, 70% deep miss. **PARTIALLY SUPPORTED.**

Best-case Phase 2 outcome: all 3 in-21-50 cases recover → 9/16 = 56% on html_table_group, meeting the ≥50% target. The 7 deep misses are out of Phase 2's reach — they cluster as:

- 3 queries about the SZZ submissions table (`/student/statni-zaverecne-zkousky/bakalarske-a-diplomove-prace/`) asking about specific staff (sekretářka, ústav UBI, Irena Vopatřilová's door number). The chunk likely doesn't contain those specific names — needs per-row chunking like `pdf_table_row`.
- 2 queries about the EN "Our Team" table asked in CZ. Likely a language-bridge problem (the EN chunk's tokens don't match CZ query tokens).
- 1 query about EN habilitation appointments table asked in CZ — same language-bridge.
- 1 query about SZZ Fotogalerie table by abbreviation "BTSM-Ing".

A deferred Sprint 16/17 candidate is **per-row chunking for html_table_group** (mirror `pdf_table_row`), which would address the 7 deep misses but requires a chunking-strategy change + reindex + risk to the working office-hours mechanism.

## Task 0.3 — `_query_asks_program_list` precision/recall probe

Probed the intent helper (`backend/intent.py:799`) across all 131 Para CS variants and all 168 Synth questions, treating `content_kind='study_program'` Synth questions as positives.

| Metric | Value | Required for Phase 1 gate |
|---|---|---|
| Precision | **0.44** | ≥ 0.85 |
| Recall | **0.74** | ≥ 0.85 |
| Para CS firings | 1 / 131 (1%) | — |
| Synth study_program TP | 14 / 19 (74%) | — |
| Synth non-study_program FP | 18 / 149 (12%) | — |

**REFUTED.** The gate is too noisy. Para CS firings are also vanishingly rare, meaning the original Phase 1 gate would have had near-zero coverage on the Para CS metric we wanted to lift.

## Task 0.4 — h4 admissions side-search firing audit

For each of the 6 H<B failures from Task 0.1, ran `_query_targets_admissions(query)` and `_query_is_administrative_howto(query)` plus `_meaningful_token_count`. None of the queries contain admissions tokens.

| Test | h4 fires? | degree_level | admin_howto |
|---|---|---|---|
| #9 SWI 2.ročník | False | - | False |
| #20 Harmonogram | False | - | False |
| #31 Ubytování | False | - | False |
| #32 Potvrzení o studiu | False | - | False |
| #42 Opakování | False | - | False |
| #49 Žádost o ukončení | False | - | True |

**Phase 3 hypothesis (h4 fires too broadly on informal queries):** 0/6 = 0%. **REFUTED.** h4 doesn't fire on any of these queries. Refining h4 cannot help these failures.

## Revised Sprint 15 plan

Three changes vs the original plan:

1. **Phase 1 pivots.** Replace "study_program diversity cap" with **admissions-page diversity cap**:
   - Mechanism still payload-keyed and Core-rule-compliant: trigger on `page_category=='admissions'`, gate on `NOT _query_targets_admissions(query)` (the existing intent helper with high precision — substring-keyed `prijim`/`uchazec`/`prijeti`, no false-positives on the H<B failure set).
   - Cap admissions chunks at `floor(0.30 * n_results)` in top-K. Push surplus to the tail (don't remove — the eval grades on full list).
   - Helps ~2-3 of the 6 H<B failures (#32, #49, possibly #31).
   - Expected Para CS gain: **+1-2 pp** (vs original +1-1.5 pp).
   - Toggle name: `h_admissions_diversity_cap`.

2. **Phase 2 stays** with revised expectations:
   - Same mechanism (anchor strengthening for non-hours `html_table_group`).
   - Expected gain on html_table_group: 38% → ~56% (3 of 10 failures recover; 7 deep misses out of reach).
   - Net Synth overall: ~+1.8 pp (3 queries × 1/168 ≈ 1.8 pp).

3. **Phase 3 dropped.** h4 isn't firing on the failures — refining it cannot help. The mechanism stays in place for queries where it currently does fire (admissions-intent queries) — those aren't broken.

## Revised target table

| Metric | Sprint 14 anchor | **Revised Sprint 15 target** |
|---|---|---|
| Para CS overall (H) | 85.5 | **≥ 86.5** (was ≥ 87.0) |
| Synth overall (H) | 70.2 | **≥ 72.0** (unchanged) |
| Synth html_table_group | 37.5 | **≥ 50.0** (unchanged) |

Floors unchanged. Stop-on-regression criteria unchanged.

## Time budget

- Phase 0: ~30 min wall-clock (vs ~95 min estimated — diagnostic scripts were faster than planned)
- Phase 1 (revised): ~40 min
- Phase 2 + reindex: ~70 min
- Final + PR: ~20 min
- **Revised total: ~160 min remaining** (saved ~95 min by completing Phase 0 fast + dropping Phase 3)

## Decision sign-off

User chose "Pivot Phase 1 → admissions cap (Recommended)" via AskUserQuestion on 2026-05-13.
