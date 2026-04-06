# FAI UTB RAG Chatbot

Czech-language RAG chatbot for the Faculty of Applied Informatics at Tomáš Baťa University in Zlín. Answers student questions using scraped web pages, PDFs, and study programme data stored in Qdrant vector DB.

## Core rule

**Never add rules or heuristics to the LLM system prompt.** Fix retrieval and chunking instead. The LLM should only receive context and answer from it.

## Architecture

```
User query → intent.py (classify & expand) → search.py (hybrid retrieval + CE rerank)
    → rag_chatbot.py (LLM generation via Ollama) → answer
```

- **config.py** — model loading (dense embedding, sparse BM25, cross-encoder reranker), Qdrant connection
- **constants.py** — single source of truth for all tuning parameters
- **intent.py** — query classification (admin, contact, calendar, programme, etc.), query expansion via LLM
- **search.py** — hybrid search (dense + sparse → RRF fusion → CE reranking → source expansion → diversity caps)
- **authority.py** — curated authority chunks for study office, admissions, fees, calendar, study rules
- **chunking.py** — text → chunks (section-aware, table-aware), with overlap
- **text_utils.py** — text cleaning, normalization
- **update_pipeline.py** — full indexing pipeline: scrape → chunk → embed → upsert to Qdrant
- **scrape_programs.py** — scrapes study programmes from UTB finder, builds artificial programme chunks
- **rag_chatbot.py** — Streamlit UI + LLM prompt construction + answer generation

## Tools

- `tools/clean_database.py` — wipe and rebuild Qdrant collection
- `tools/diagnose_query.py` — debug retrieval for a single query
- `tools/download_pdfs.py` — download PDFs from FAI website
- `tools/clean_pdfs.py` — remove corrupt/empty PDFs
- `tools/json_statistics.py` — stats on scraped JSON data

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

# Re-index everything (caution: takes a while)
python update_pipeline.py

# Re-index with collection reset (needed for schema/quantization changes)
python update_pipeline.py --reset

# Diagnose a single query
python tools/diagnose_query.py "jaké jsou podmínky přijetí"

# Start the chatbot UI
streamlit run rag_chatbot.py
```

## Tech stack

- **Embeddings**: intfloat/multilingual-e5-large-instruct (1024-dim, 384 tokens)
- **Sparse**: Qdrant BM25
- **Reranker**: jinaai/jina-reranker-v2-base-multilingual
- **Vector DB**: Qdrant (local server at 127.0.0.1:6333)
- **LLM**: Llama 3.1 via Ollama (remote at 10.5.32.17:11434)
- **UI**: Streamlit
- **GPU**: NVIDIA RTX 3050 Ti (4GB VRAM)

## Testing conventions

- `test_retrieval.py` defaults to full+log mode; use `--no-full` / `--no-log` to disable
- Tests check both retrieval (sources found) and LLM generation (keywords in answer)
- Some failures are LLM generation variance, not retrieval bugs — rerun single test to confirm
- Always run full test suite before committing changes that affect retrieval

## Embedding prefixes (E5-instruct)

All encode() calls must use the correct prefix:
- **Queries**: `"query: "` prefix
- **Documents/passages**: `"passage: "` prefix

Missing prefixes will silently degrade retrieval quality.
