# FAI UTB AI Asistent — RAG Chatbot

Retrieval-Augmented Generation (RAG) chatbot for the **Faculty of Applied Informatics (FAI), Tomas Bata University in Zlín (UTB)**. Answers student and applicant questions strictly from faculty data — never from the model's own knowledge.

---

## Goal

Provide accurate, up-to-date answers about FAI UTB (study programs, contacts, schedules, admission, study plans, regulations, etc.) using only the official faculty data. The bot must:

- Answer **exclusively** from retrieved documents.
- Say *"Na tuto otázku nemám v databázi dostatek informací."* when the answer is not in the context.
- **Never hallucinate** or use background knowledge.
- **Prefer newer information** (newer academic year, newer publication date).
- Answer **in Czech**, concisely but completely.

---

## Data Sources

| Source | Format | Location |
|---|---|---|
| FAI website (web crawl via Elasticsearch) | JSON export | `utb-fai-2025-05-12.json` |
| Faculty PDF documents (mdocs, forms, plans) | PDF files | `downloaded_pdfs/` |

Web post types indexed: `page`, `post`, `contacts`, `mdocs-posts`.

---

## Architecture

```
ES JSON export + PDFs
        │
        ▼
update_pipeline.py          ← incremental ingestion
  • clean & chunk text (200 words, 20 overlap)
  • per-page PDF extraction (pdfplumber)
  • contact card parsing
  • dense embeddings  → paraphrase-multilingual-mpnet-base-v2 (768-dim)
  • sparse embeddings → BM25 (Qdrant/bm25)
        │
        ▼
Qdrant vector DB            ← local (qdrant_database/) or Docker (QDRANT_URL)
  collection: fai_utb
  hybrid search: dense + sparse, fused via Reciprocal Rank Fusion
        │
        ▼
rag_chatbot.py              ← query interface
  • query expansion (synonyms/variants)
  • hybrid retrieval (TOP_K=20, min cosine=0.42)
  • result diversification
  • format context with metadata
        │
        ▼
Ollama (llama3.1:latest)    ← LLM at http://10.5.32.17:11434
  • strict system prompt (context-only answers)
  • temperature=0.3, max_tokens=1500
```

---

## Key Components

### `rag_chatbot.py` — Main Chatbot
- Connects Qdrant + Ollama.
- Hybrid search: dense (MPNET) + sparse (BM25), fused with RRF.
- System prompt enforces 17 strict rules (context-only, Czech, no hallucination, prefer newer info, exact name matching for contacts, etc.).
- Streams responses token by token.
- Deduplicates and diversifies retrieved chunks.

### `update_pipeline.py` — Ingestion Pipeline
- Processes the Elasticsearch JSON export and downloaded PDFs.
- **Incremental**: only re-indexes changed documents (MD5 hash comparison).
- Splits text into word-window chunks (200 words, 20-word overlap).
- Parses contact cards individually so each person gets their own chunk.
- Extracts tables from PDFs per-page using `pdfplumber`.
- GPU-accelerated embeddings (auto-detects CUDA).
- Run modes:
  ```
  python update_pipeline.py              # incremental update
  python update_pipeline.py --reset      # full rebuild
  python update_pipeline.py --content novy.json  # custom source file
  ```

### `newPdfDownload.py` — PDF Downloader
- Downloads PDFs referenced in the ES export.
- Input: `fai_analysis_output/pdf_urls.txt`
- Output: `downloaded_pdfs/`
- Parallel downloads (5 workers), handles `mdocs-file=ID` URL pattern.

### `clean_database.py` — Database Cleanup
- Removes orphaned or outdated points from Qdrant.

### `diagnose_query.py` / `test_retrieval.py` — Debugging
- Test and inspect retrieval quality for specific queries.

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `QDRANT_DB_PATH` | `qdrant_database` | Local Qdrant path |
| `QDRANT_URL` | env var | Remote Qdrant server (Docker mode) |
| `COLLECTION_NAME` | `fai_utb` | Qdrant collection |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-mpnet-base-v2` | Dense embeddings |
| `SPARSE_MODEL` | `Qdrant/bm25` | Sparse embeddings |
| `OLLAMA_URL` | `http://10.5.32.17:11434/api/generate` | Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.1:latest` | LLM model |
| `TOP_K_RESULTS` | `20` | Retrieved chunks |
| `MIN_DENSE_SIMILARITY` | `0.42` | Cosine similarity threshold |
| `CHUNK_SIZE` | `200` words | Text chunk size |
| `CHUNK_OVERLAP` | `20` words | Chunk overlap |
| `EMBEDDING_DEVICE` | auto | Force `cuda` or `cpu` |

---

## Dependencies

```
pip install qdrant-client[fastembed] sentence-transformers requests tqdm pdfplumber
# Optional for GPU:
pip install torch  # CUDA build
```

Requires a running Ollama instance (`ollama serve`) with `llama3.1` pulled.

---

## Running

```bash
# 1. Download PDFs (if new ones are referenced in the JSON)
python newPdfDownload.py

# 2. Build / update the vector database
python update_pipeline.py

# 3. Start the chatbot
python rag_chatbot.py
```

---

## Chatbot Answer Rules (System Prompt Summary)

1. Answer **only** from the provided context.
2. If no answer in context → *"Na tuto otázku nemám v databázi dostatek informací."*
3. Never invent information; never answer from own knowledge.
4. Answer in **Czech**, concisely. Lists must be complete, not truncated.
5. **Prefer newer** information: newer academic year > older; dedicated pages > general pages.
6. For contact queries: return **all** available phone/mobile numbers.
7. For study plans: match program + degree + year; use the newest academic year available.
8. Distinguish between different stipend types, do not mix their conditions.
9. Operational info (study department hours/contacts): prefer dedicated `/studijni-oddeleni/` pages over news articles.
10. Temporary changes from news articles apply only when the user explicitly asks about a limited period.

---

## Project Structure

```
AI asistent UTB/
├── rag_chatbot.py          # Main chatbot (query + LLM)
├── update_pipeline.py      # Ingestion pipeline (ES JSON + PDFs → Qdrant)
├── newPdfDownload.py       # PDF downloader
├── clean_database.py       # Database cleanup
├── clean_pdfs.py           # PDF cache cleanup
├── diagnose_query.py       # Retrieval diagnostics
├── test_retrieval.py       # Retrieval tests
├── jsonStatistics.py       # ES JSON analysis
├── utb-fai-2025-05-12.json # Elasticsearch export (web crawl)
├── downloaded_pdfs/        # Downloaded PDF files + .cache.txt files
├── qdrant_database/        # Local Qdrant vector DB
├── fai_analysis_output/    # Analysis outputs, PDF URL lists
├── deprecated/             # Old/unused scripts
└── utb assistent.drawio    # Architecture diagram
```
