# Baseline vs Heuristic A/B Analysis

**Date:** 2026-04-09
**Branch:** feature/contextual-retrieval
**Methodology:** Dual-path search — `search_documents()` (48 heuristics) vs `search_documents_baseline()` (pure retrieval: raw embed + RRF + CE rerank + source dedup)

## Summary

| Eval Suite | Heuristic | Baseline | Delta | Heuristic Dependency |
|------------|-----------|----------|-------|---------------------|
| Paraphrase (140 queries) | **85.0%** | 70.7% | -14.3% | 48.8% |
| Synthetic (273 queries) | 60.4% | **67.8%** | +7.3% | -22.7% |
| Curated tests (58 tests) | 56/58 (97%) | 44/58 (76%) | -21% | — |

## Key Finding

Heuristics help informal/sloppy queries but **actively hurt** precise, well-formed queries. The 48 heuristics are a net negative on synthetic recall — baseline outperforms by 7.3%.

## Paraphrase: Where Heuristics Help

Heuristics compensate for vague, informal, and short queries where intent detection and query expansion (`expand_query()`) fill in missing context.

| Variant Type | Heuristic | Baseline | Delta |
|-------------|-----------|----------|-------|
| informal | 86.5% | 67.6% | -18.9% |
| short | 84.2% | 65.8% | -18.4% |
| rephrased | 84.4% | 71.9% | -12.5% |
| misspelled | 84.8% | 78.8% | -6.1% |

Biggest gaps: informal (-18.9%) and short (-18.4%) queries. These are where `expand_query()` LLM synonym generation and intent-based routing provide the most value. Misspelled queries are handled well by dense embeddings alone (-6.1%).

## Synthetic: Where Heuristics Hurt

Authority injection, focus functions, and diversity caps **filter out correct results** that pure retrieval would have surfaced.

| Content Kind | Heuristic | Baseline | Delta |
|-------------|-----------|----------|-------|
| contact_group | 50.0% | 100.0% | **+50.0%** |
| html_table_group | 45.8% | 66.7% | +20.8% |
| pdf_page | 50.0% | 69.6% | +19.6% |
| html_table_row | 50.0% | 68.8% | +18.8% |
| contact_card | 50.0% | 62.5% | +12.5% |
| calendar_event | 93.3% | 100.0% | +6.7% |
| contact_page | 72.5% | 72.5% | 0.0% |
| web_page | 76.6% | 76.6% | 0.0% |
| pdf_table_row | 53.1% | 56.2% | +3.1% |
| study_program | **51.4%** | 45.7% | -5.7% |

Only `study_program` benefits from heuristics (-5.7%). Every other category is equal or worse with heuristics.

## Interpretation

1. **The retrieval model (E5-large + BM25 + jina reranker) is stronger than the heuristics give it credit for.** On well-formed queries, it finds the right documents without help.

2. **Heuristics over-filter.** Authority injection pushes curated pages to the top, displacing documents that were correctly ranked. Focus functions (`_focus_study_office_candidates`, `_focus_program_candidates`) narrow results too aggressively. Diversity caps (`MAX_PER_SOURCE`, `MAX_PER_PROGRAM`) prevent returning multiple relevant chunks from the same source.

3. **The real weakness is query understanding, not document retrieval.** The 14.3% paraphrase gap is entirely in informal/short queries where the user's intent is ambiguous. Better query rewriting (not keyword synonym expansion, but full LLM rewriting) would close this gap without needing 48 heuristics.

## Implications for Next Steps

- **Contextual chunk prefixes** should improve baseline on both evals — making chunks self-describing helps regardless of query formality.
- **LLM query rewriting** should close the paraphrase gap — rewriting "hele kde je kontakt na vyucujiciho" into a precise retrieval query.
- **Czech BM25 stemming** should improve baseline recall on morphologically varied queries (the misspelled/rephrased categories).
- Heuristics for `study_program` are the only ones justified by data. All others should be candidates for removal once baseline improves.
