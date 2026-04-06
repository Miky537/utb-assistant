#!/usr/bin/env python3
"""
Single source of truth for all tunable pipeline constants.

Every numeric/string parameter that affects retrieval quality, chunking,
embedding, reranking, or search behaviour lives here.  Individual modules
import what they need — no magic literals scattered across files.
"""

# =============================================================================
# CHUNKING
# =============================================================================

CHUNK_SIZE           = 300   # words – narrative chunk size
CHUNK_OVERLAP        = 30    # words – overlap between consecutive chunks
SECTION_CHUNK_SIZE   = 500   # words – section-aware chunking upper bound
MIN_CONTENT_LENGTH   = 100   # chars – minimum meaningful content
TABLE_GROUP_MAX_ROWS = 15    # max rows kept together in a single web-table chunk

# Parent-child chunking (disabled for now — kept for future feature branch)
CHILD_CHUNK_SIZE     = 120   # words – child chunk embedded for retrieval
CHILD_CHUNK_OVERLAP  = 20    # words – overlap between consecutive children

# =============================================================================
# EMBEDDING
# =============================================================================

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large-instruct"
DENSE_VECTOR_SIZE    = 1024
SPARSE_MODEL_NAME    = "Qdrant/bm25"

# E5-instruct requires task-specific prefixes for queries and passages
E5_QUERY_PREFIX      = "query: "
E5_PASSAGE_PREFIX    = "passage: "
E5_MAX_SEQ_LENGTH    = 384   # tokens – 300-word chunks ≈ 350 tokens in Czech

# =============================================================================
# RERANKER
# =============================================================================

RERANKER_MODEL_NAME  = "jinaai/jina-reranker-v2-base-multilingual"
RERANKER_MAX_LENGTH  = 1024  # tokens – model's max input length
RERANKER_TEXT_CHARS  = 1500  # chars of chunk text passed to the cross-encoder
RERANK_TOP_N         = 20    # candidates scored by cross-encoder per query
ADMIN_RERANK_CAP     = 50    # upper cap for admin-query reranking pool

# =============================================================================
# LLM  (Ollama)
# =============================================================================

OLLAMA_DEFAULT_URL   = "http://10.5.32.17:11434/api/generate"
OLLAMA_DEFAULT_MODEL = "llama3.1:latest"
EXPAND_QUERY_TIMEOUT = 5     # seconds – max wait for query expansion LLM call
EXPAND_QUERY_MAX_TOKENS = 60 # num_predict for query expansion

# =============================================================================
# SEARCH
# =============================================================================

TOP_K_RESULTS              = 15   # final results returned to the LLM
DENSE_PREFETCH_LIMIT       = 300  # dense vector candidates in first stage
SPARSE_PREFETCH_LIMIT      = 500  # BM25 candidates in first stage
RRF_LIMIT_MULTIPLIER       = 8    # RRF output = TOP_K * this
CONTACT_PREFETCH_LIMIT     = 30   # contact-specific search candidates
CONTACT_RESULT_LIMIT       = 5    # max contact results merged
ADMIN_WEB_PREFETCH_LIMIT   = 200  # admin web-page search candidates
ADMIN_SPARSE_PREFETCH_LIMIT = 120 # admin sparse search candidates
CALENDAR_SOURCE_CAP        = 5    # max calendar chunks per source

# =============================================================================
# RELEVANCE  THRESHOLDS
# =============================================================================

MIN_CE_RELEVANCE  = 0.15   # CE score below this → low-confidence warning to LLM
MIN_CE_REJECT     = 0.08   # CE score below this → hard rejection (off-topic)
CE_CONTEXT_MARGIN = 0.30   # include results within this margin of best CE score
CE_EXTRA_MARGIN   = 0.40   # wider margin for authority pages
CE_ABS_FLOOR      = 0.20   # absolute minimum CE score for inclusion

# =============================================================================
# DIVERSITY  CAPS
# =============================================================================

MAX_PER_SOURCE  = 3   # max chunks from one page in final results
MAX_PER_PROGRAM = 5   # max chunks per study programme in final results

# =============================================================================
# INTENT  DETECTION  THRESHOLDS
# =============================================================================

SPECIFIC_TOPIC_THRESHOLD  = 0.83  # cosine sim to classify as specific-topic query (E5-large range: 0.80-0.95)
OFFICE_HOURS_THRESHOLD    = 0.93  # cosine sim to classify as office-hours query (E5-large range: 0.80-0.95)
CONTACT_QUERY_THRESHOLD   = 0.90  # cosine sim to classify as contact query (E5-large range: 0.80-0.95)

# =============================================================================
# QDRANT
# =============================================================================

COLLECTION_NAME = "fai_utb"

# =============================================================================
# AUTHORITY  CACHE
# =============================================================================

AUTHORITY_CACHE_VERSION = 5  # bumped: new embedding model

# =============================================================================
# UPDATE  PIPELINE
# =============================================================================

INDEXING_BATCH_SIZE     = 32   # chunks per Qdrant upsert batch (32 fits 4GB VRAM with e5-large)
CHUNK_SCHEMA_VERSION   = 5    # bumped: new embedding model, no parent-child
