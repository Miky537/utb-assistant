# FAI UTB Chatbot

A Czech-language Retrieval-Augmented Generation (RAG) chatbot for the **Faculty of Applied Informatics at Tomas Bata University in Zlín** (`fai.utb.cz`). It answers student questions strictly from indexed faculty data (web pages, PDFs, study-programme metadata) and refuses with `"Na tuto otázku nemám v databázi dostatek informací."` when the retrieved context does not support an answer. No external LLM APIs, no LangChain / LlamaIndex — custom Python orchestration over Qdrant, BGE-M3, Jina v2, and Ollama.

This is the implementation companion to a Master's thesis on Czech-language RAG retrieval.

## Stack at a glance

| Layer | Component | Notes |
| --- | --- | --- |
| Vector DB | **Qdrant 1.13.6** (Docker) | Self-hosted, REST on `127.0.0.1:6333`. Collection `fai_utb_bge`. Int8 scalar quantization. |
| Dense embedder | **BAAI/bge-m3** (1024-dim) | Served as a local FastAPI/uvicorn process on `127.0.0.1:8000`. CPU fallback in `backend/bge_client.py`. |
| Sparse embedder | **Qdrant BM25** (`Qdrant/bm25` via fastembed) | Three sparse legs per chunk: raw, Czech-lemmatised (simplemma), TF-weighted (BM25F-style). |
| Hybrid fusion | **RRF** | Server-side in Qdrant via `prefetch` API. |
| Reranker | **jinaai/jina-reranker-v2-base-multilingual** | Cross-encoder, GPU. Top-80 reranked, top-20 returned. |
| LLM | **qwen3:14b** via **Ollama** | Local, `keep_alive=-1` (resident). `num_ctx=16384`. Default fallback constant is `llama3.1:latest` but `.env` overrides to qwen3:14b in production. |
| Backend | **FastAPI + uvicorn** | NDJSON streaming `/chat` on `127.0.0.1:8080`. |
| Frontend | **React 19 + Vite + Tailwind + shadcn/ui** | SPA in `frontend/`, served via Caddy. |
| Reverse proxy | **Caddy** | `:8888`. Serves SPA, proxies `/chat`, `/healthz`, `/readyz` to FastAPI. |
| Framework | **None** (custom orchestration) | No LangChain, LlamaIndex, Haystack — all retrieval logic in `backend/search.py`. |

Running stack uses ~15 GB of the L4 GPU's 24 GB: qwen3:14b ~11.4 GB, the FastAPI process (Jina v2 + Qdrant client + sparse model) ~2.4 GB, BGE-M3 ~1.3 GB.

## What's where

```
backend/                       Python package (all retrieval, ingest, LLM glue)
  api/                         FastAPI app (main.py, routes.py, schemas.py, auth.py)
  ingest/                      Indexing pipeline (chunking, PDF, scraping, update)
  tests/                       pytest test suite
  tools/                       Maintenance + diagnostic CLIs
  eval/                        A/B + faithfulness eval framework + datasets
  docs/                        Architecture.md, EVAL_RESULTS.md, TODO.md
  data/                        Scraped JSON, downloaded PDFs (gitignored)
  constants.py                 Single source of truth for tuning parameters
  search.py                    Hybrid retrieval + CE rerank
  rag_chatbot.py               LLM glue + legacy Streamlit UI; exports chat_stream
  bge_client.py                BGE-M3 remote API client + CPU fallback
  priors.py                    Payload-keyed authority + recency prior
  intent.py                    Query classification helpers
  authority.py                 Curated authority chunks
  config.py                    Env loading + shared model initialisation
frontend/                      React 19 SPA (Vite, Tailwind, shadcn/ui)
deploy/                        systemd units, Caddy config, bootstrap scripts
CLAUDE.md                      Repo conventions + Core rule (no per-URL heuristics)
README.md                      This file
```

For deep architectural detail see [`backend/docs/Architecture.md`](backend/docs/Architecture.md). For the rolling history of eval runs and decision rationales see [`backend/docs/EVAL_RESULTS.md`](backend/docs/EVAL_RESULTS.md).

## Quick start (development)

Prerequisites: Python 3.12, Docker, an Ollama server with `qwen3:14b` pulled, and GPU drivers (NVIDIA L4 in the reference deployment; a 4 GB consumer GPU works for everything except the LLM itself).

```bash
git clone https://github.com/Miky537/utb-assistant.git
cd utb-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Create .env (see deploy/env/ for templates; never commit secrets).
cp deploy/env/example.env .env       # then edit

# Required external services (one shell each):
docker compose up -d qdrant                                      # Qdrant on :6333
.venv/bin/uvicorn backend.archive.deploy_bge_api_server:app \
    --host 127.0.0.1 --port 8000                                 # BGE-M3 on :8000
# Ollama is assumed to be running and serving qwen3:14b
```

Two run modes for the chatbot itself:

```bash
# Production-aligned: FastAPI + NDJSON streaming on :8080
.venv/bin/uvicorn backend.api.main:app --host 127.0.0.1 --port 8080

# Legacy dev UI: Streamlit on :8501 (the chat_stream entry remains the same)
streamlit run backend/rag_chatbot.py
```

For a single-machine reverse-proxy setup with the SPA, see [`deploy/README.md`](deploy/README.md). It documents the Caddy config, systemd units, and secrets layout.

## Indexing

The corpus is built once and updated incrementally. From a clean repo with `.env` configured:

```bash
# Full reindex (downloads missing PDFs, scrapes WP, embeds, upserts to Qdrant).
.venv/bin/python backend/ingest/update_pipeline.py --reset

# Incremental: re-runs but skips already-indexed chunks by content hash.
.venv/bin/python backend/ingest/update_pipeline.py
```

The pipeline auto-downloads any PDF listed in `backend/data/scraped/pdf_urls.txt` that is missing from `backend/data/downloaded_pdfs/`. To skip the download step on offline machines, add `--no-download-pdfs`.

## Evaluation

The retrieval pipeline is graded against two datasets (see `backend/eval/`):

- `paraphrases.json` — 44 base questions expanded into **131 Czech variants** (types: `informal`, `short`, `misspelled`, `rephrased`) plus a 26-query English canary set.
- `synthetic_questions.json` — **168 synthetic recall queries** across 10 content kinds, generated from chunk-source pairs and manually reviewed.

```bash
# Full A/B: heuristic path vs pure baseline (RRF + CE) on Para CS + EN + Synth.
.venv/bin/python -u backend/eval/compare_variants.py --log

# Subset:
.venv/bin/python backend/eval/compare_variants.py --only para --log
.venv/bin/python backend/eval/compare_variants.py --only synth --log

# Faithfulness (qwen3:14b judges answers against context).
.venv/bin/python -u backend/eval/run_faithfulness_eval.py

# Unit tests.
.venv/bin/python -m pytest backend/tests/
```

Every eval run that produces new numbers should append a row to [`backend/docs/EVAL_RESULTS.md`](backend/docs/EVAL_RESULTS.md) following the convention documented there.

## Project status

- **Primary maintainer:** Miša Kopčil (Master's thesis, FAI UTB).
- **Production deployment:** single GCP VM with NVIDIA L4. Reverse-proxy + SPA at `http://136.117.177.252:8888/` behind Caddy.
- **Production retrieval path (since `22dc1a9`):** pure RRF + CE rerank, no query-class heuristics. The heuristic code paths remain in `backend/search.py` for A/B telemetry via `compare_variants.py` but are not on the user-facing path.
- **License:** TBD (thesis project — contact the maintainer before reuse).
