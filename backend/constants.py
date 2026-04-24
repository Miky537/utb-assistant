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

CHUNK_SIZE           = 250   # words – narrative chunk size
CHUNK_OVERLAP        = 30    # words – overlap between consecutive chunks
SECTION_CHUNK_SIZE   = 500   # words – section-aware chunking upper bound
MIN_CONTENT_LENGTH   = 100   # chars – minimum meaningful content
TABLE_GROUP_MAX_ROWS = 15    # max rows kept together in a single web-table chunk

# =============================================================================
# EMBEDDING
# =============================================================================

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"  # used by experimental/research scripts only; production loads via bge_client.BgeM3Embedder
DENSE_VECTOR_SIZE    = 1024
SPARSE_MODEL_NAME    = "Qdrant/bm25"

# Czech stopwords — removed before BM25 encoding to reduce noise
# High-frequency function words that hurt BM25 precision
CZECH_STOPWORDS = frozenset({
    # pronouns & determiners
    "já", "ty", "on", "ona", "ono", "my", "vy", "oni", "ony",
    "ten", "ta", "to", "ti", "ty", "tato", "tento", "toho", "tomu", "tom",
    "tím", "této", "těch", "těm", "těmi",
    "svůj", "své", "svého", "svému", "svém", "svým", "svou", "svých", "svými",
    "který", "která", "které", "kteří", "kterou", "kterého", "kterému", "kterém",
    "co", "což", "kdo",
    "můj", "tvůj", "jeho", "její", "jejich", "náš", "váš",
    "mě", "mně", "mi", "mnou", "tě", "ti", "tobě", "tebou",
    "ho", "mu", "ji", "jí", "jej", "ní", "něj", "něm", "němu",
    "nás", "nám", "námi", "vás", "vám", "vámi", "je", "jim", "jimi", "nich", "nim", "nimi",
    "se", "si", "sebe", "sobě", "sebou",
    # auxiliary & modal verbs
    "být", "jsem", "jsi", "je", "jsme", "jste", "jsou",
    "byl", "byla", "bylo", "byli", "byly",
    "bude", "budu", "budeš", "budeme", "budete", "budou",
    "moci", "může", "mohou", "můžu", "můžeš", "můžeme", "můžete",
    "muset", "musí", "musím", "musíš", "musíme", "musíte",
    "mít", "má", "mám", "máš", "máme", "máte", "mají", "měl", "měla", "mělo",
    # prepositions
    "v", "ve", "na", "do", "z", "ze", "s", "se", "k", "ke", "o", "u",
    "od", "ode", "po", "pro", "při", "před", "přes", "přede",
    "za", "mezi", "nad", "nade", "pod", "pode", "bez", "beze", "kromě", "mimo",
    # conjunctions
    "a", "i", "ale", "nebo", "ani", "že", "aby", "když", "než", "protože",
    "neboť", "pokud", "jestliže", "ačkoliv", "přestože", "zatímco",
    # particles & adverbs
    "ne", "ano", "tak", "také", "jen", "již", "už", "pak", "asi", "snad",
    "pouze", "ještě", "dále", "velmi", "více", "tedy", "však", "totiž",
    "právě", "vlastně", "takže", "přitom", "tady", "tam", "kde", "kam",
    "jak", "proč", "kdy", "jako",
    # other frequent
    "by", "že", "nic", "něco", "někdo", "každý", "všechny", "všech",
})

# Common Czech student slang → canonical multi-word query expansion.
# Keys and expansion terms are in diacritic-stripped lowercase form.
# `_slang_expand()` matches keys against tokens of `_normalize_match_text(query)`
# (which strips diacritics), so the diacritic variant of any trigger (e.g.
# 'státnice') hits the same entry as the stripped form ('statnice') — no need
# to list both. Pattern mirrors the inline "prijimaci" expansion in
# intent._prepare_bm25_query.
#
# v1 (2026-04-24): minimal evidence-based set — single trigger derived from
# production grep of fai-chat-api journald logs (215 retrieval events /
# 130 unique queries; `statnice` appeared in 10 events / 5 unique queries,
# ~3.8 %; no other slang term had a single hit in the window). Adding more
# triggers requires either (a) ≥2 unique production hits, or (b) a matching
# test case in `backend/eval/paraphrases_slang.json` (dataset TODO) where
# the baseline fails and the expansion flips it to pass.
#
# IMPORTANT: any change to this dict (add/remove/rename) must bump
# SLANG_EXPANSION_VERSION below and record a new EVAL_RESULTS.md row.
SLANG_EXPANSION_VERSION = 2
SLANG_EXPANSIONS = {
    'statnice': ['statni zaverecne zkousky', 'szz', 'statni', 'zaverecne', 'zkousky'],
}

# Sidecar to SLANG_EXPANSIONS: canonical parent-page URL for each slang
# trigger.  When a slang token is matched in a query, search_documents
# scrolls Qdrant by exact URL and authority-pins the chunk (CE=1.0,
# bypasses CE_ABS_FLOOR via the CE_AUTHORITY_FLOOR path).  Motivation:
# Jina reranker is calibrated on formal text, so slang queries yield
# max_CE ≈ 0.15–0.20 (below the default floor 0.20), and the defining
# chunk gets pruned even though it is the topically correct answer.
#
# v2 (2026-04-24):
#   • `statnice` → parent page of the SZZ section on fai.utb.cz
#     (title "Státní závěrečné zkoušky (SZZ)", content_kind web_page,
#     verified indexed as chunk id 33d0b1ac-3aed-5a5c-8c52-fb1aaf22e113).
#
# Invariants:
#   1. Every key here MUST also exist in SLANG_EXPANSIONS.
#   2. The URL MUST correspond to a currently indexed chunk; verify via
#      Qdrant scroll (`source` == URL) when adding or editing entries.
#   3. Changing this dict requires bumping SLANG_EXPANSION_VERSION and
#      recording a new EVAL_RESULTS.md row.
SLANG_CANONICAL_URLS = {
    'statnice': 'https://fai.utb.cz/student/statni-zaverecne-zkousky/statni-zaverecne-zkousky-szz/',
}

# BGE-M3 takes raw text with no prefix; kept as empty strings so any legacy
# call sites in tools/eval that still concatenate prefixes remain harmless.
E5_QUERY_PREFIX      = ""
E5_PASSAGE_PREFIX    = ""
E5_MAX_SEQ_LENGTH    = 512   # legacy; only referenced by experiment_contextual.py

# =============================================================================
# RERANKER
# =============================================================================

RERANKER_MODEL_NAME  = "jinaai/jina-reranker-v2-base-multilingual"
RERANKER_MAX_LENGTH  = 1024  # tokens – model's max input length
RERANKER_TEXT_CHARS  = 1500  # chars of chunk text passed to the cross-encoder
RERANK_TOP_N         = 20    # candidates scored by cross-encoder per query (40 hangs on 4GB VRAM)
ADMIN_RERANK_CAP     = 30    # upper cap for admin-query reranking pool

# =============================================================================
# LLM  (Ollama)
# =============================================================================

# Localhost default — sane for any self-contained deployment (VM, Docker, CI).
# External endpoints (school server, Cloudflare tunnel) are developer overrides
# via .env on the notebook.
OLLAMA_DEFAULT_URL   = "http://127.0.0.1:11434/api/generate"
# Legacy external endpoints, kept for reference; set via OLLAMA_URL in .env:
#   school:         http://10.5.32.17:11434/api/generate
OLLAMA_TUNNEL_URL    = "https://wiring-earlier-musician-quiz.trycloudflare.com/api/generate"
OLLAMA_DEFAULT_MODEL = "llama3.1:latest"
OLLAMA_JUDGE_MODEL_DEFAULT = "qwen3:14b"
JUDGE_CONTEXT_CHARS  = 30000  # chars of context passed to faithfulness judge (must fit in num_ctx 16384)
OLLAMA_COMPARE_MODELS = ["llama3.1:8b", "gemma3:4b", "qwen3.5:4b", "phi4-mini:latest", "qwen3:14b"]
# Timeouts must cover a cold-load of the Ollama model (~30-45 s for qwen3:14b on L4).
# Too-short values silently fall through intent.py's bare `except` and degrade retrieval:
# a timed-out expand_query returns the raw query → no synonym match in hybrid search →
# wrong top-N. See 2026-04-22 retrieval-drift incident.
EXPAND_QUERY_TIMEOUT = 60    # seconds – max wait for query expansion LLM call
EXPAND_QUERY_MAX_TOKENS = 60 # num_predict for query expansion
REWRITE_QUERY_TIMEOUT = 60   # seconds – max wait for full query rewrite LLM call
REWRITE_QUERY_MAX_TOKENS = 100 # num_predict for query rewrite
CHAT_MAX_TOKENS         = 600  # num_predict for main /chat answer (~450 Czech words, 10-15 s on L4)
LLM_TEMPERATURE         = 0.3  # sampling temperature for /chat answer. 2026-04-23 ablation (see test_logs/temp_ablation_*): 0.1 → 0.3 costs ~1.7pp Faith% (noise band), Faith+P% unchanged at 93.3%. 0.3 buys livelier phrasing + better Markdown compliance without new unfaithful cases.

# One num_ctx shared by ALL Ollama calls (warmup, /chat, expand_query,
# rewrite_query). If values differ between calls, Ollama reallocates the
# model's KV cache on GPU, which adds tens of seconds to the first query
# after a switch (e.g. warmup uses default 4096, runtime /chat uses 8192).
# See 2026-04-22 cold-start incident.
OLLAMA_NUM_CTX = 16384
MAX_CONTEXT_CHARS    = 40000 # chars – hard cap on context sent to LLM (~10K tokens)

# =============================================================================
# SEARCH
# =============================================================================

TOP_K_RESULTS              = 20   # final results returned to the LLM (bumped from 12: L4 GPU + 16K ctx have headroom)
DENSE_PREFETCH_LIMIT       = 300  # dense vector candidates in first stage
SPARSE_PREFETCH_LIMIT      = 500  # BM25 candidates in first stage
RRF_LIMIT_MULTIPLIER       = 8    # RRF output = TOP_K * this
CONTACT_PREFETCH_LIMIT     = 30   # contact-specific search candidates
CONTACT_RESULT_LIMIT       = 5    # max contact results merged
ADMIN_WEB_PREFETCH_LIMIT   = 200  # admin web-page search candidates
ADMIN_SPARSE_PREFETCH_LIMIT = 120 # admin sparse search candidates
CALENDAR_SOURCE_CAP        = 5    # max calendar chunks per source

# Additive RRF score boost for `post_type='page'` chunks on queries without a
# temporal marker. Magnitude is intentionally smaller than the typical fused
# 3-prefetch RRF max (~3/60 ≈ 0.05) so the boost acts as a tie-break-style
# nudge: an evergreen static page wins ties with a similarly-scored news post,
# but a strongly relevant news post still beats a marginal page. Larger values
# (e.g. 0.15) would put every `page` above every `post` regardless of true
# relevance and could push relevant news out of the top-RERANK_TOP_N pool,
# hiding it from CE entirely. Escalate stepwise (0.03 → 0.05 → 0.10) only if
# diagnose evidence shows it's needed, and re-run compare_variants between
# steps to bound the regression on the eval set.
PAGE_TYPE_BOOST            = 0.10  # additive RRF score boost for post_type='page' chunks

# =============================================================================
# RELEVANCE  THRESHOLDS
# =============================================================================

MIN_CE_RELEVANCE  = 0.15   # CE score below this → low-confidence warning to LLM
MIN_CE_REJECT     = 0.15   # CE score below this → hard rejection (off-topic)
CE_CONTEXT_MARGIN = 0.30   # include results within this margin of best CE score
CE_EXTRA_MARGIN   = 0.40   # wider margin for authority pages
CE_ABS_FLOOR      = 0.20   # absolute minimum CE score for inclusion
CE_AUTHORITY_FLOOR = 0.10  # minimum CE score for authority chunks (lower than regular)

# =============================================================================
# INTENT  DETECTION  THRESHOLDS
# =============================================================================

SPECIFIC_TOPIC_THRESHOLD  = 0.60  # cosine sim to classify as specific-topic query (BGE-M3 range: 0.25-0.78)
OFFICE_HOURS_THRESHOLD    = 0.77  # cosine sim to classify as office-hours query (BGE-M3 range: 0.27-0.93)
CONTACT_QUERY_THRESHOLD   = 0.57  # cosine sim to classify as contact query (BGE-M3 range: 0.27-0.76)

# =============================================================================
# QDRANT
# =============================================================================

COLLECTION_NAME = "fai_utb_bge"
# Legacy E5 collection kept as cold backup — not queried by production code
COLLECTION_NAME_LEGACY_E5 = "fai_utb"

# =============================================================================
# BGE-M3  (remote embedding API)
# =============================================================================

# Localhost default — same rationale as OLLAMA_DEFAULT_URL above. External
# GCP/tunnel endpoints are dev overrides via BGE_M3_API_URL in .env.
BGE_M3_API_URL_DEFAULT  = "http://127.0.0.1:8000/embed"
# Legacy external endpoints, kept for reference:
#   hosted GCP:   http://34.122.31.175:8000/embed
#   cf tunnel:    https://learning-shoe-withdrawal-wayne.trycloudflare.com/embed
BGE_M3_API_TIMEOUT      = 120   # seconds per API request
BGE_M3_API_BATCH_SIZE   = 32  # texts per API call (GPU can handle 32 with max_length=1024)

# =============================================================================
# AUTHORITY  CACHE
# =============================================================================

AUTHORITY_CACHE_VERSION = 7  # bumped: revert stopword removal

# =============================================================================
# UPDATE  PIPELINE
# =============================================================================

INDEXING_BATCH_SIZE     = 32   # chunks per Qdrant upsert batch (32 fits 4GB VRAM with e5-large)
CHUNK_SCHEMA_VERSION   = 7    # bumped: revert stopword removal
