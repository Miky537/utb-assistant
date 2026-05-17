# FAI UTB RAG Chatbot

Czech-language RAG chatbot for the Faculty of Applied Informatics at Tomas Bata University in Zlin. Answers student questions using scraped web pages, PDFs, and study programme data stored in Qdrant vector DB.

## Core rule

**Never add rules or heuristics to the LLM system prompt.** Fix retrieval and chunking instead. The LLM should only receive context and answer from it.

**The rule extends to retrieval and chunking too.** Per-URL boosts, hand-crafted chunk anchors keyed to specific queries, authority pins targeting one question, CE-score overrides — all are heuristics displaced by one layer. They ship as a fix but accumulate as load-bearing hacks: every new student query not anticipated by the author regresses. Prefer mechanisms that key on **payload metadata** (post_type, published_at, content_kind, section_heading, language) or **structural properties** (paragraph shape, table row count, URL depth) over mechanisms that key on **specific URLs, specific queries, or specific words in the query**. When a canonical page must be surfaced for a class of queries, `backend/authority.py` is the named home for curated chunks; don't hide the same thing as "data enrichment" in chunking.

## Repo layout

```
backend/                        # všechen backend kód
  rag_chatbot.py                # Streamlit UI + LLM generation (entry)
  search.py, intent.py, authority.py, config.py, constants.py, bge_client.py
  ingest/                       # doc processing + indexing pipeline
    text_utils.py, pdf_extraction.py, chunking.py, update_pipeline.py, scrape_programs.py
  tests/
    test_retrieval.py
  tools/                        # maintenance skripty
  eval/                         # eval framework + datasety
  data/                         # velké gitignored artefakty (PDFs, scraped)
  docs/                         # Architecture.md, EVAL_RESULTS.md, IMPROVEMENTS_PLAN.md, TODO.md
  archive/                      # revertované experimenty (nic odtud neimportuje)
frontend/                       # placeholder pro budoucí frontend
test_logs/                      # audit trail pro EVAL_RESULTS.md (v rootu, gitignored)
```

**Import konvence:** všechny moduly se importují absolutně od `backend`:
`from backend.config import ...`, `from backend.ingest.text_utils import ...`.
Entry-point skripty mají `sys.path` shim na repo root.

## Architecture

```
User query -> backend/intent.py (classify & expand) -> backend/search.py (hybrid retrieval + CE rerank)
    -> backend/rag_chatbot.py (LLM generation via Ollama) -> answer
```

- **backend/config.py** -- model loading (dense embedding, sparse BM25, cross-encoder reranker), Qdrant connection
- **backend/constants.py** -- single source of truth for ALL tuning parameters and config values (URLs, thresholds, model names)
- **backend/intent.py** -- query classification (admin, contact, calendar, programme, etc.), query expansion via LLM
- **backend/search.py** -- hybrid search (dense + sparse -> RRF fusion -> CE reranking -> source expansion -> diversity caps)
- **backend/authority.py** -- curated authority chunks for study office, admissions, fees, calendar, study rules
- **backend/ingest/chunking.py** -- text -> chunks (section-aware, table-aware), with overlap
- **backend/ingest/text_utils.py** -- text cleaning, normalization
- **backend/ingest/update_pipeline.py** -- full indexing pipeline: auto-download missing PDFs -> scrape -> chunk -> embed -> upsert to Qdrant
- **backend/ingest/pdf_download.py** -- `download_missing_pdfs()`: skip-on-exists parallel PDF downloader, used by pipeline + standalone tool
- **backend/ingest/scrape_programs.py** -- scrapes study programmes from UTB finder, builds artificial programme chunks
- **backend/rag_chatbot.py** -- Streamlit UI + LLM prompt construction + answer generation
- **backend/bge_client.py** -- BGE-M3 remote embedding API wrapper (retry, batching, health check)

## FAQ semantic cache layer (pre-RAG)

A pre-RAG cache returns hand-curated Czech answers for ~15 common student
FAQs. Hit path bypasses retrieval + LLM entirely; miss path falls back to
the full RAG pipeline reusing the cache-lookup embedding (no re-embed).

- Collection: `faq_cache` (dense-only, 1024-dim COSINE, no sparse vectors).
- Threshold: `FAQ_SIMILARITY_THRESHOLD=0.90`; ambiguity margin `FAQ_TOP1_TOP2_MARGIN=0.04`.
- Cache is consulted **only on first-turn queries** (`history` empty); multi-turn follow-ups always go through the full RAG path.
- Data: `data/faq/<slug>.yaml` (committed; user-editable). One file per `canonical_id`. 5–10 paraphrase variants per canonical question, each becomes a separate Qdrant point sharing the same `canonical_answer`.
- Indexer: `python backend/ingest/index_faq.py [--reset]`.
- Variant generation (offline, qwen3:14b): `python scripts/generate_faq_variants.py data/faq/*.yaml`. Idempotent: manual variant edits are preserved across re-runs.
- Calibration eval: `python scripts/eval_faq_cache.py` → `evaluation/faq_cache_results.md`.
- Routing: `backend/faq_cache.py:lookup_faq` is called from `backend/api/routes.py:producer` before `chat_stream`.

Out of MVP (Future-work in thesis): LLM-as-judge revalidation, source
fingerprinting / chunk-hash invalidation, TTL by content volatility,
admin UI, user-feedback button, log-mined FAQ candidates, L1 in-memory
cache, per-item threshold overrides.

## Search variants (backend/search.py)

- `search_documents(query, n_results, rerank_top_n, dense_vec=None)` -- production path. `dense_vec` is optional; if supplied (e.g. by the FAQ cache lookup), skips the BGE re-embed. Includes 4 heuristics: `h1_query_expansion` (LLM synonym expansion), `h3_contact_side_search`, `h5_admin_contact_ce`, `ce_pipeline`. `disabled` is a `frozenset[str]` of toggle names for ablation eval; default `None` = all on.
- `search_documents_baseline` and `search_documents_rewrite` were retired in Sprint 16; only the production path remains.
- `_retrieval_core()` -- shared helper: RRF fusion + CE rerank, accepts pre-computed dense vectors.

## Tools (backend/tools/)

- `backend/tools/clean_database.py` -- wipe and rebuild Qdrant collection
- `backend/tools/diagnose_query.py` -- debug retrieval for a single query
- `backend/tools/reindex_bge.py` -- re-index all chunks into fai_utb_bge with BGE-M3 embeddings (checkpoint, health check)
- `backend/tools/download_pdfs.py` -- thin CLI wrapper nad `backend/ingest/pdf_download.py` (běžně volat netřeba — `update_pipeline.py` to dělá sám)
- `backend/tools/clean_pdfs.py` -- remove corrupt/empty PDFs
- `backend/tools/json_statistics.py` -- stats on scraped JSON data

## Eval framework (backend/eval/)

- `backend/eval/compare_variants.py` -- A/B comparison of search variants (--rewrite, --only para/synth, --log)
- `backend/eval/compare_models.py` -- multi-LLM faithfulness comparison (llama3.1:8b, qwen3:14b, …)
- `backend/eval/run_full_eval.py` -- unified eval runner (paraphrase + synthetic + faithfulness)
- `backend/eval/benchmark_embeddings.py` -- embedding model discrimination comparison
- `backend/eval/paraphrases.json` -- 140 paraphrase queries (4 types: informal, short, misspelled, rephrased)
- `backend/eval/synthetic_questions.json` -- 273 synthetic recall queries with known source chunks

## Key commands

```bash
# Run retrieval test suite (full mode with logging)
python backend/tests/test_retrieval.py

# Run single test
python backend/tests/test_retrieval.py --test 13

# Run without full LLM check (retrieval-only)
python backend/tests/test_retrieval.py --no-full

# Run without writing log file
python backend/tests/test_retrieval.py --no-log

# Run with baseline search (no heuristics)
python backend/tests/test_retrieval.py --baseline

# A/B comparison: heuristic vs baseline
# NOTE: always use `python -u` for long-running evals so stdout is unbuffered
# and progress is visible in real time (especially when piped to a log file).
python -u backend/eval/compare_variants.py --log

# A/B paraphrase only (faster)
python backend/eval/compare_variants.py --only para --log

# Multi-model faithfulness comparison
python -u backend/eval/compare_models.py

# Embedding model benchmark
python backend/eval/benchmark_embeddings.py --limit 50

# Re-index everything with BGE-M3 (auto-stahuje chybějící PDFka proti pdf_urls.txt; takes a while, requires API)
python backend/ingest/update_pipeline.py

# Same, but skip auto-download (offline / když znáš že máš všechna PDFka)
python backend/ingest/update_pipeline.py --no-download-pdfs

# Re-index only (no scrape) via dedicated BGE tool
python backend/tools/reindex_bge.py

# Re-index with collection reset (needed for schema/quantization changes)
python backend/ingest/update_pipeline.py --reset

# Diagnose a single query
python backend/tools/diagnose_query.py "jake jsou podminky prijeti"

# Start the chatbot UI
streamlit run backend/rag_chatbot.py
```

## Tech stack

- **Embeddings (production)**: BAAI/bge-m3 (1024-dim) via remote API, with local CPU fallback in `backend/bge_client.py`. No query prefixes — pass raw text.
- **Sparse**: Qdrant BM25 + simplemma Czech lemmatization (dual sparse vectors)
- **Reranker**: jinaai/jina-reranker-v2-base-multilingual
- **Vector DB**: Qdrant (local server at 127.0.0.1:6333), collection `fai_utb_bge`. Legacy E5 collection `fai_utb` kept as cold backup (see `COLLECTION_NAME_LEGACY_E5`).
- **LLM**: Llama 3.1 via Ollama (remote at 10.5.32.17:11434)
- **UI**: Streamlit
- **GPU**: NVIDIA RTX 3050 Ti (4GB VRAM) -- RERANK_TOP_N must stay at 20 (40 causes hangs)

## Testing conventions

- `backend/tests/test_retrieval.py` defaults to full+log mode; use `--no-full` / `--no-log` to disable
- Tests check both retrieval (sources found) and LLM generation (keywords in answer)
- Test failures are retrieval issues, not LLM variance -- always investigate retrieval first
- Always run full test suite before committing changes that affect retrieval

## Eval results tracking

`backend/docs/EVAL_RESULTS.md` is the rolling table of all paraphrase/synthetic/ablation/rank-sweep results,
for reuse in the thesis. **After every eval run that produces new numbers, append a row** with:
date, one-line change description, short commit hash, Para(H)/Para(B)/Synth(H)/Synth(B),
relative path to the `test_logs/*.log` file, and a one-line note on any surprising finding.
Sections: A/B runs, Ablations, Rank sweep, Faithfulness. Never delete old rows; add a retraction
note if a measurement is later found wrong.

## Config conventions

- **backend/constants.py is the single source of truth** for all config values (URLs, thresholds, model names, batch sizes)
- Never hardcode config values in multiple files; always import from `backend.constants`
- Environment variables override `backend/constants.py` defaults (parsed in `backend/config.py`)

## Style conventions

- **Commit messages: short and descriptive.** One-line title; body only when context is genuinely needed (e.g. eval numbers, rationale). Title follows the repo's `prefix: short description` style (`feat`, `fix`, `docs`, `eval`, or `Sprint N — ...`). No multi-paragraph summaries of what the diff already shows.
- **Code comments: minimal.** Default to no comments. Add one only when the *why* is non-obvious (hidden constraint, surprising invariant, workaround for a specific bug). One short line each — never multi-line blocks or docstring paragraphs.
- **Function purpose: one-line docstring** describing what the function does, when a docstring is warranted. Skip docstrings for tiny private helpers whose names already say it.

## Known limitations

Documented exceptions and architectural constraints. Don't try to "fix" these without first reading the linked eval rows — past attempts have regressed.

- **Q-form anchor in `chunking.py:_build_anchor_sentence`** — the keyword-gated Q-form ("Kdy má {parent} otevřeno?") for opening-hours pages is a documented Core-rule exception, kept intentionally. **Topic-word repetition** (e.g. "otevřeno" + "hodiny" + "{parent}" co-occurring in one short anchor) is what carries the BM25 signal that pulls the canonical `/uredni-hodiny/` chunk into the retrieval pool — NOT the FAI/UTB suffix on its own. Sprint-4 toggle test (replacing Q-form with a content-kind-agnostic FAI/UTB-only suffix) regressed Para CS H −0.8 / EN H −3.8 aggregate AND pulled the canonical chunk OUT of top-12 for `"kdy má otevřeno studijní oddělení"`. Reverted in Sprint 5. See EVAL_RESULTS rows tagged `9231bd3` (Sprint 4 attempt) and the Sprint 5 row.
- **Jina v2 cross-encoder narrative-prose bias** — `jinaai/jina-reranker-v2-base-multilingual` consistently scores narrative posts higher than table-anchored canonical pages when both lexically match the query (e.g. "Provoz Studijního oddělení FAI…" aktualita beats `/uredni-hodiny/` table on `"kdy má otevřeno studijní oddělení"`). The CE rerank is the binding constraint: prior tweaks (canonical bonus, news demote) operate pre-CE and CE then overrides them. Documented mitigation: chunk linearization (rendering tables to one Q+A line per row in a parallel pseudo-narrative chunk) — future work, not yet implemented. Sprint 5 ships a UX-side mitigation only: `_reorder_canonical_first` swaps canonical above stale Aktuality posts in the context block (post-retrieval, pre-format_context), and system-prompt rule 7 instructs the LLM to cite both with `"k tomu aktuálně"`. Does NOT change CE scores.
