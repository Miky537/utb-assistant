# FAI UTB AI Assistant

Retrieval-Augmented Generation (RAG) chatbot for the Faculty of Applied Informatics at Tomas Bata University. Answers exclusively from indexed faculty data — does not use its own knowledge beyond the provided context.

## Goal

Provide concise, accurate answers about FAI UTB from real faculty sources:

- study programmes and study plans
- contacts and organizational pages
- deadlines, schedules and PDF documents
- admissions, scholarships and study regulations

When the answer is not supported by retrieved context, the chatbot returns:

`Na tuto otázku nemám v databázi dostatek informací.`

## Data Sources

| Source | Format | Location |
| --- | --- | --- |
| FAI web content export | JSON | `fai_analysis_output/usable_content.json` |
| PDF URL list | text | `fai_analysis_output/pdf_urls.txt` |
| Downloaded PDF documents | PDF | `downloaded_pdfs/` |
| Study programme overview from UTB | HTML scrape | `scrape_programs.py` |

Indexed web content types: `page`, `post`, `contacts`, `mdocs-posts`.

## Current Architecture

```text
usable_content.json + downloaded_pdfs/ + scraped study programs
        |
        v
update_pipeline.py
  - loads web content and PDFs
  - incremental comparison via content hashes
  - text cleaning and chunking
  - PDF table and calendar event extraction
  - dense embeddings + sparse BM25 embeddings
        |
        v
Qdrant (`fai_utb`)
  - local storage (`qdrant_database/`) or remote server via `QDRANT_URL`
  - hybrid retrieval via dense + sparse + RRF fusion
        |
        v
config.py
  - shared model initialization, Qdrant client and global state
        |
        +--> intent.py
        |     query intent detection, programme/year extraction, synonyms and BM25 normalization
        |
        +--> authority.py
        |     authoritative pages, cache, ranking and result pinning
        |
        +--> search.py
        |     hybrid search, reranking, diversity capping and authority injection
        |
        v
rag_chatbot.py
  - context formatting
  - Ollama LLM query
  - CLI chat loop
```

## Main Files

### `rag_chatbot.py`

Main CLI chatbot.

- initializes authority cache
- checks Ollama server availability
- calls retrieval via `search.py`
- assembles context and streams LLM response

Run:

```bash
python rag_chatbot.py
```

### `update_pipeline.py`

Main ingest pipeline for Qdrant.

- reads `fai_analysis_output/usable_content.json`
- loads PDFs from `downloaded_pdfs/`
- supports incremental update and full rebuild
- automatically includes scraped study programmes from `scrape_programs.py`

Run:

```bash
python update_pipeline.py
python update_pipeline.py --reset
python update_pipeline.py --content fai_analysis_output/usable_content.json --pdfs downloaded_pdfs
```

### `config.py`

Shared configuration and startup:

- `.env` loading
- dense model, sparse model and reranker initialization
- Qdrant connection
- shared utilities for other modules

### `search.py`

Retrieval layer:

- dense embedding of the query
- BM25 sparse embedding
- hybrid Qdrant query
- cross-encoder reranking
- result diversity capping and authority page handling

### `intent.py`

Query heuristics and normalization:

- study programme, degree level and year detection
- LLM-based query expansion
- BM25 query normalization
- query type detection (contacts, office hours, schedule, etc.)

### `authority.py`

Authoritative source rules:

- student affairs office pages
- admissions
- scholarships
- study regulations
- academic calendar

Cache is stored in `.authority_cache.json`.

### `scrape_programs.py`

Study programme scraper from the UTB website. Called automatically by the pipeline, but can also run standalone:

```bash
python scrape_programs.py
python scrape_programs.py --json
```

### Refactor Helper Modules

The repo contains smaller modules extracted from the pipeline:

- `text_utils.py` — text cleaning, chunking, date/calendar parsing, contact parsing, language detection
- `pdf_extraction.py` — PDF text/table extraction, formatting, caching
- `chunking.py` — document chunk building with metadata

These modules contain the logic that was previously inlined in `update_pipeline.py`.

## Tools and Diagnostics

Helper scripts are in `tools/`:

- `tools/download_pdfs.py` — download PDFs from `fai_analysis_output/pdf_urls.txt`
- `tools/clean_pdfs.py` — clean PDF cache files
- `tools/clean_database.py` — rebuild a clean Qdrant database
- `tools/diagnose_query.py` — detailed diagnostics for a specific query
- `tools/json_statistics.py` — statistics on the web content export
- `tools/test_calendar_parser.py` — quick test of the academic calendar parser

Download PDFs:

```bash
python tools/download_pdfs.py
```

## Testing

The repo does not use a standard `pytest` suite as the main entry point. The primary regression check is:

```bash
python test_retrieval.py
```

CLI flags:

```bash
python test_retrieval.py              # default: retrieval + LLM checks + log output
python test_retrieval.py --no-full    # retrieval only, no LLM validation
python test_retrieval.py --test SWI   # only tests whose name contains "SWI"
python test_retrieval.py --no-log     # skip writing to test_logs/
```

Test run results are saved to `test_logs/`.

## Configuration

### Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `QDRANT_DB_PATH` | `qdrant_database` | Local Qdrant storage path |
| `QDRANT_URL` | unset | Remote Qdrant server URL |
| `COLLECTION_NAME` | `fai_utb` | Collection name |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Dense embedding model |
| `SPARSE_MODEL` | `Qdrant/bm25` | Sparse embedding model |
| `OLLAMA_URL` | `http://10.5.32.17:11434/api/generate` | Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.1:latest` | LLM model |
| `TOP_K_RESULTS` | `15` | Final retrieval result count |
| `MIN_DENSE_SIMILARITY` | `0.42` | Dense similarity threshold |
| `RERANKER_MODEL` | `jinaai/jina-reranker-v2-base-multilingual` | Cross-encoder reranker |
| `RERANK_TOP_N` | `40` | Candidates scored by reranker |
| `MIN_CE_RELEVANCE` | `0.15` | CE score below which the LLM receives a low-confidence warning |
| `MIN_CE_REJECT` | `0.08` | CE score below which the query is hard-rejected (off-topic) |
| `EMBEDDING_DEVICE` | auto | Force `cuda` or `cpu` for embeddings |
| `DENSE_PREFETCH_LIMIT` | `300` | Dense vector prefetch candidate count |
| `SPARSE_PREFETCH_LIMIT` | `500` | BM25 sparse prefetch candidate count |
| `RRF_LIMIT_MULTIPLIER` | `8` | RRF fusion limit as multiple of `TOP_K_RESULTS` |
| `CONTACT_PREFETCH_LIMIT` | `30` | Prefetch limit for contact-specific search |
| `CONTACT_RESULT_LIMIT` | `5` | Max contact search results |
| `CALENDAR_SOURCE_CAP` | `5` | Max chunks per source for calendar events |
| `CE_CONTEXT_MARGIN` | `0.25` | CE score margin from best for context inclusion |
| `CE_EXTRA_MARGIN` | `0.35` | Wider CE margin for authority-injected docs |
| `CE_ABS_FLOOR` | `0.20` | Absolute CE score floor (below = pruned) |

### Pipeline arguments

`update_pipeline.py` supports:

- `--content` — path to `usable_content.json`
- `--pdfs` — path to the PDF folder
- `--output` — path to local Qdrant DB
- `--collection` — collection name
- `--reset` — delete the collection and rebuild from scratch

## Dependencies

Core install:

```bash
pip install qdrant-client[fastembed] sentence-transformers requests tqdm pdfplumber beautifulsoup4 nltk
```

Optional:

```bash
pip install torch
pip install simplemma
```

- `torch` enables CUDA acceleration for embeddings
- `nltk` enables sentence-aware chunking (Punkt tokenizer for Czech); falls back to word-window splitting if absent
- `simplemma` enables index-time lemmatization for the `sparse_lemma` BM25 vector; falls back to raw text if absent

A running Ollama server with the model specified in `OLLAMA_MODEL` is required.

## Optional Qdrant via Docker

The repo includes a simple `docker-compose.yml` for Qdrant:

```bash
docker compose up -d
```

Then set `QDRANT_URL=http://localhost:6333`.

## Typical Workflow

```bash
# 1. Optionally start Qdrant
docker compose up -d

# 2. Download new PDF files
python tools/download_pdfs.py

# 3. Update / build the index
python update_pipeline.py

# 4. Start the chatbot
python rag_chatbot.py

# 5. Verify retrieval
python test_retrieval.py --no-full
```

## Project Structure

```text
AI asistent UTB/
|-- rag_chatbot.py
|-- update_pipeline.py
|-- config.py
|-- search.py
|-- intent.py
|-- authority.py
|-- text_utils.py
|-- pdf_extraction.py
|-- chunking.py
|-- scrape_programs.py
|-- test_retrieval.py
|-- docker-compose.yml
|-- .authority_cache.json
|-- fai_analysis_output/
|   |-- usable_content.json
|   `-- pdf_urls.txt
|-- downloaded_pdfs/
|-- qdrant_database/
|-- test_logs/
|-- tools/
|   |-- download_pdfs.py
|   |-- clean_database.py
|   |-- clean_pdfs.py
|   |-- diagnose_query.py
|   |-- json_statistics.py
|   `-- test_calendar_parser.py
`-- utb assistent.drawio
```

## Notes

- This README describes the current working tree structure, not historical script names.
- `update_pipeline.py` is still the main ingest script, though most logic has been extracted into smaller modules.
- The project depends heavily on local data, the Qdrant index, and an available Ollama server.
