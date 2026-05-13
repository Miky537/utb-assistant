#!/usr/bin/env python3
"""Single source of truth for tunable pipeline constants."""

# =============================================================================
# CHUNKING
# =============================================================================

CHUNK_SIZE           = 250   # words
CHUNK_OVERLAP        = 30    # words
SECTION_CHUNK_SIZE   = 500   # words
MIN_CONTENT_LENGTH   = 100   # chars
TABLE_GROUP_MAX_ROWS = 15    # max rows in a single web-table chunk

# =============================================================================
# EMBEDDING
# =============================================================================

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"  # used by experimental scripts only; production loads via bge_client.BgeM3Embedder
DENSE_VECTOR_SIZE    = 1024
SPARSE_MODEL_NAME    = "Qdrant/bm25"

# Czech stopwords removed before BM25 encoding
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
    # temporal fillers — both diacritic and stripped forms because lookup
    # compares raw lowercased tokens against this set
    "teď", "ted", "nyní", "nyni", "dnes", "aktuálně", "aktualne",
    "momentálně", "momentalne", "současně", "soucasne",
    # other frequent
    "by", "že", "nic", "něco", "někdo", "každý", "všechny", "všech",
})

# Czech student slang -> canonical query expansion. Keys and expansion terms
# in diacritic-stripped lowercase. Bump SLANG_EXPANSION_VERSION on any change.
SLANG_EXPANSION_VERSION = 2
SLANG_EXPANSIONS = {
    'statnice': ['statni zaverecne zkousky', 'szz', 'statni', 'zaverecne', 'zkousky'],
    # 'studijni' alone is ambiguous (adjective vs. noun shorthand for studijní oddělení);
    # anti-trigger guards in intent._slang_expand handle adjective sense.
    'studijni': ['studijni oddeleni', 'studium@fai.utb.cz'],
}

# Canonical URL -> slang aliases prepended to link-list summary during chunking
# so the CE reranker picks up slang as a lexical anchor for informal queries.
SLANG_URL_ALIASES = {
    'https://fai.utb.cz/student/statni-zaverecne-zkousky/statni-zaverecne-zkousky-szz/': ['statnice'],
}

# Token prefix (diacritic-stripped, matches inflected forms via startswith)
# -> diacritic-bearing word spliced in after it by _expand_truncated_query.
# Anti-trigger reuses _STUDIJNI_ADJECTIVE_GUARDS (intent.py).
SHORTHAND_INSERTIONS = {
    'studijni': 'oddělení',
}

# BGE-M3 takes raw text with no prefix; kept empty for legacy call sites.
E5_QUERY_PREFIX      = ""
E5_PASSAGE_PREFIX    = ""
E5_MAX_SEQ_LENGTH    = 512   # legacy; only referenced by experiment_contextual.py

# =============================================================================
# RERANKER
# =============================================================================

RERANKER_MODEL_NAME  = "jinaai/jina-reranker-v2-base-multilingual"
RERANKER_MAX_LENGTH  = 1024  # tokens
RERANKER_TEXT_CHARS  = 1500  # chars of chunk text passed to CE
RERANK_TOP_N         = 20    # 4GB VRAM cap; 40 hangs
ADMIN_RERANK_CAP     = 30

# =============================================================================
# LLM  (Ollama)
# =============================================================================

OLLAMA_DEFAULT_URL   = "http://127.0.0.1:11434/api/generate"
OLLAMA_TUNNEL_URL    = "https://wiring-earlier-musician-quiz.trycloudflare.com/api/generate"
OLLAMA_DEFAULT_MODEL = "llama3.1:latest"
OLLAMA_JUDGE_MODEL_DEFAULT = "qwen3:14b"
JUDGE_CONTEXT_CHARS  = 30000  # must fit in num_ctx 16384
OLLAMA_COMPARE_MODELS = ["llama3.1:8b", "gemma3:4b", "qwen3.5:4b", "phi4-mini:latest", "qwen3:14b"]
# Timeouts must cover cold-load of Ollama model (~30-45s for qwen3:14b on L4).
EXPAND_QUERY_TIMEOUT = 60    # seconds
EXPAND_QUERY_MAX_TOKENS = 60
REWRITE_QUERY_TIMEOUT = 60   # seconds
REWRITE_QUERY_MAX_TOKENS = 100
CHAT_MAX_TOKENS         = 4096  # headroom for long structured tables
LLM_TEMPERATURE         = 0.3

# Shared by ALL Ollama calls; differing values cause GPU KV cache reallocation.
OLLAMA_NUM_CTX = 16384
MAX_CONTEXT_CHARS    = 16000 # ~4K Czech tokens; Sprint 14 sweep-selected for TTFT

# =============================================================================
# SEARCH
# =============================================================================

TOP_K_RESULTS              = 20
DENSE_PREFETCH_LIMIT       = 300
SPARSE_PREFETCH_LIMIT      = 500
RRF_LIMIT_MULTIPLIER       = 8    # RRF output = TOP_K * this
CONTACT_PREFETCH_LIMIT     = 30
CONTACT_RESULT_LIMIT       = 5
ADMIN_WEB_PREFETCH_LIMIT   = 200
ADMIN_SPARSE_PREFETCH_LIMIT = 120
CALENDAR_SOURCE_CAP        = 5    # max calendar chunks per source
SUBJECT_LIST_BYPASS_MAX    = 25   # max pdf_table_row chunks pinned by subject-list bypass

# Authority + recency prior folded multiplicatively into RRF scores.
# prior is a weighted geometric mean of payload factors (see backend/priors.py),
# clipped to [0.1, 1.0]. Weights below sum to 1.0.
# adjusted = score * (1.0 + ALPHA_PRIOR * (prior - 0.5))
PRIOR_WEIGHT_POST_TYPE    = 0.30
PRIOR_WEIGHT_CONTENT_KIND = 0.30
PRIOR_WEIGHT_URL_DEPTH    = 0.25
PRIOR_WEIGHT_RECENCY      = 0.15
ALPHA_PRIOR               = 0.45
RECENCY_HALF_LIFE_DAYS    = 365   # post_type='post' (aktuality)
RECENCY_HALF_LIFE_DAYS_CALENDAR = 365  # calendar_event / pdf_table_row via academic_year_start

# WP-category-keyed multiplicative demote (applied OUTSIDE the geometric mean).
# Sourced from terms.category[].name on web docs; see priors._news_category_factor.
NEWS_CATEGORY_AGE_THRESHOLD_DAYS     = 540  # 18 m — generic Aktuality a akce posts
CALENDAR_CATEGORY_AGE_THRESHOLD_DAYS = 365  # 12 m — year-bound Kalendář / Důležitá data
NEWS_CATEGORY_DEMOTE_FACTOR     = 0.5   # soft floor for stale aktuality
CALENDAR_CATEGORY_DEMOTE_FACTOR = 0.3   # hard floor for stale calendar items

# Multiplicative penalty applied to CE score when chunk's degree_level
# mismatches query intent. Only applies when BOTH are non-empty (chunks
# without degree_level are unaffected — generic admin pages, news, etc.).
# 0.45 keeps a high-CE chunk (>=0.7) above CE_ABS_FLOOR while pulling
# mid-CE cross-degree directives below the context margin.
DEGREE_LEVEL_DEMOTE_FACTOR = 0.45

# =============================================================================
# RELEVANCE  THRESHOLDS
# =============================================================================

MIN_CE_RELEVANCE  = 0.30   # below -> low-confidence warning
MIN_CE_REJECT     = 0.15   # below -> hard rejection
CE_CONTEXT_MARGIN = 0.30   # margin from best CE score
CE_EXTRA_MARGIN   = 0.40   # wider margin for authority pages
CE_ABS_FLOOR      = 0.20
CE_AUTHORITY_FLOOR = 0.10

# Surface-form refusal markers — shared by runtime (chat_stream hedge gate) and
# eval (Faith refusal accounting). Lowercased substring match against the answer.
#
# TODO: This is a temporary hardcoded surface-form list. The structurally correct
# replacement is a small router LLM call (e.g. qwen3:1.5b or a logit-only classifier)
# that classifies the first ~30 chars of generation as refusal / answer without
# string matching. Adds ~300-800ms latency per partial-zone query — worth it once
# we have evidence the surface list is missing real variations the bot produces.
# Until then this list is the cheapest correct-enough detector; extend it when a
# new refusal phrasing shows up in production logs.
REFUSAL_PHRASES = [
    "nemám v databázi dostatek informací",
    "pouze na otázky týkající se fai",
    "upřesněte prosím",
    "který program máte na mysli",
]
# Chars of LLM output to buffer before deciding whether to emit the hedge banner.
# Sized to cover the longest refusal phrase plus a 15-20 char Czech prefix
# ("Bohužel, " / "Na tuto otázku ") before the refusal lemma.
HEDGE_GATE_BUFFER_CHARS = 80

# =============================================================================
# INTENT  DETECTION  THRESHOLDS
# =============================================================================

SPECIFIC_TOPIC_THRESHOLD  = 0.60  # cosine sim, BGE-M3 range 0.25-0.78
OFFICE_HOURS_THRESHOLD    = 0.77  # cosine sim, BGE-M3 range 0.27-0.93
CONTACT_QUERY_THRESHOLD   = 0.57  # cosine sim, BGE-M3 range 0.27-0.76
ARCHIVE_QUERY_THRESHOLD   = 0.60  # cosine sim; mid-tight to avoid surfacing stale archives on current-info queries

# =============================================================================
# QDRANT
# =============================================================================

COLLECTION_NAME = "fai_utb_bge"
COLLECTION_NAME_LEGACY_E5 = "fai_utb"  # cold backup, not queried in production

# =============================================================================
# BGE-M3  (remote embedding API)
# =============================================================================

BGE_M3_API_URL_DEFAULT  = "http://127.0.0.1:8000/embed"
BGE_M3_API_TIMEOUT      = 120   # seconds
BGE_M3_API_BATCH_SIZE   = 32  # max_length=1024 fits 32 on GPU

# =============================================================================
# UPDATE  PIPELINE
# =============================================================================

INDEXING_BATCH_SIZE     = 32   # 32 chunks fits 4GB VRAM with e5-large
CHUNK_SCHEMA_VERSION   = 10
