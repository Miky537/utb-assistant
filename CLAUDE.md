# FAI UTB RAG Chatbot

Czech-language RAG chatbot for the Faculty of Applied Informatics at Tomas Bata University in Zlin. Answers student questions using scraped web pages, PDFs, and study programme data stored in Qdrant vector DB.

## Core rule

**Never add rules or heuristics to the LLM system prompt.** Fix retrieval and chunking instead. The LLM should only receive context and answer from it.

## Architecture

```
User query -> intent.py (classify & expand) -> search.py (hybrid retrieval + CE rerank)
    -> rag_chatbot.py (LLM generation via Ollama) -> answer
```

- **config.py** -- model loading (dense embedding, sparse BM25, cross-encoder reranker), Qdrant connection
- **constants.py** -- single source of truth for ALL tuning parameters and config values (URLs, thresholds, model names)
- **intent.py** -- query classification (admin, contact, calendar, programme, etc.), query expansion via LLM
- **search.py** -- hybrid search (dense + sparse -> RRF fusion -> CE reranking -> source expansion -> diversity caps)
- **authority.py** -- curated authority chunks for study office, admissions, fees, calendar, study rules
- **chunking.py** -- text -> chunks (section-aware, table-aware), with overlap
- **text_utils.py** -- text cleaning, normalization
- **update_pipeline.py** -- full indexing pipeline: scrape -> chunk -> embed -> upsert to Qdrant
- **scrape_programs.py** -- scrapes study programmes from UTB finder, builds artificial programme chunks
- **rag_chatbot.py** -- Streamlit UI + LLM prompt construction + answer generation
- **bge_client.py** -- BGE-M3 remote embedding API wrapper (retry, batching, health check)

## Search variants (search.py)

- `search_documents(query, n_results, disabled=None)` -- production path with 5 heuristics (down from 30 after the 2026-04-11 rank-sweep cleanup): `h1_query_expansion` (LLM synonym expansion), `h3_contact_side_search`, `h5_admin_contact_ce`, `orgpage_injection`, `ce_pipeline`. `disabled` is a `frozenset[str]` of toggle names for ablation eval; default `None` = all on.
- `search_documents_baseline()` -- pure retrieval, no heuristics (for A/B eval)
- `search_documents_rewrite()` -- baseline + LLM query rewriting (ON HOLD, negative results)
- `_retrieval_core()` -- shared helper: RRF fusion + CE rerank

## Tools

- `tools/clean_database.py` -- wipe and rebuild Qdrant collection
- `tools/diagnose_query.py` -- debug retrieval for a single query
- `tools/reindex_bge.py` -- re-index all chunks into fai_utb_bge with BGE-M3 embeddings (checkpoint, health check)
- `tools/download_pdfs.py` -- download PDFs from FAI website
- `tools/clean_pdfs.py` -- remove corrupt/empty PDFs
- `tools/json_statistics.py` -- stats on scraped JSON data

## Eval framework (eval/)

- `eval/compare_variants.py` -- A/B comparison of search variants (--rewrite, --only para/synth, --log)
- `eval/run_full_eval.py` -- unified eval runner (paraphrase + synthetic + faithfulness)
- `eval/benchmark_embeddings.py` -- embedding model discrimination comparison
- `eval/paraphrases.json` -- 140 paraphrase queries (4 types: informal, short, misspelled, rephrased)
- `eval/synthetic_questions.json` -- 273 synthetic recall queries with known source chunks

## Key commands

```bash
# Run retrieval test suite (full mode with logging)
python test_retrieval.py

# Run single test
python test_retrieval.py --test 13

# Run without full LLM check (retrieval-only)
python test_retrieval.py --no-full

# Run without writing log file
python test_retrieval.py --no-log

# Run with baseline search (no heuristics)
python test_retrieval.py --baseline

# A/B comparison: heuristic vs baseline
# NOTE: always use `python -u` for long-running evals so stdout is unbuffered
# and progress is visible in real time (especially when piped to a log file).
python -u eval/compare_variants.py --log

# A/B paraphrase only (faster)
python eval/compare_variants.py --only para --log

# Embedding model benchmark
python eval/benchmark_embeddings.py --limit 50

# Re-index everything with BGE-M3 (caution: takes a while, requires API)
python update_pipeline.py

# Re-index only (no scrape) via dedicated BGE tool
python tools/reindex_bge.py

# Re-index with collection reset (needed for schema/quantization changes)
python update_pipeline.py --reset

# Diagnose a single query
python tools/diagnose_query.py "jake jsou podminky prijeti"

# Start the chatbot UI
streamlit run rag_chatbot.py
```

## Tech stack

- **Embeddings (production)**: BAAI/bge-m3 (1024-dim) via remote API, with local CPU fallback in `bge_client.py`. No query prefixes — pass raw text.
- **Sparse**: Qdrant BM25 + simplemma Czech lemmatization (dual sparse vectors)
- **Reranker**: jinaai/jina-reranker-v2-base-multilingual
- **Vector DB**: Qdrant (local server at 127.0.0.1:6333), collection `fai_utb_bge`. Legacy E5 collection `fai_utb` kept as cold backup (see `COLLECTION_NAME_LEGACY_E5`).
- **LLM**: Llama 3.1 via Ollama (remote at 10.5.32.17:11434)
- **UI**: Streamlit
- **GPU**: NVIDIA RTX 3050 Ti (4GB VRAM) -- RERANK_TOP_N must stay at 20 (40 causes hangs)

## Testing conventions

- `test_retrieval.py` defaults to full+log mode; use `--no-full` / `--no-log` to disable
- Tests check both retrieval (sources found) and LLM generation (keywords in answer)
- Test failures are retrieval issues, not LLM variance -- always investigate retrieval first
- Always run full test suite before committing changes that affect retrieval

## Eval results tracking

`EVAL_RESULTS.md` is the rolling table of all paraphrase/synthetic/ablation/rank-sweep results,
for reuse in the thesis. **After every eval run that produces new numbers, append a row** with:
date, one-line change description, short commit hash, Para(H)/Para(B)/Synth(H)/Synth(B),
relative path to the `test_logs/*.log` file, and a one-line note on any surprising finding.
Sections: A/B runs, Ablations, Rank sweep, Faithfulness. Never delete old rows; add a retraction
note if a measurement is later found wrong.

## Config conventions

- **constants.py is the single source of truth** for all config values (URLs, thresholds, model names, batch sizes)
- Never hardcode config values in multiple files; always import from constants.py
- Environment variables override constants.py defaults (parsed in config.py)
