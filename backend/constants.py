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
    # temporal / "current state" fillers — universal stopwords in factual
    # queries, both diacritic and stripped forms because callers compare
    # raw lowercased tokens against this set (no diacritic normalisation
    # in the lookup path). Surfaced 2026-04-25 by the "Kdo je teď děkan?"
    # bug: the extra token flipped the query past the h1_query_expansion
    # < 4 word gate, retrieval lost expansion synonyms, dense embedding
    # then matched historical PDFs with the previous dean instead of the
    # current contact page.
    "teď", "ted", "nyní", "nyni", "dnes", "aktuálně", "aktualne",
    "momentálně", "momentalne", "současně", "soucasne",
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
    # 'studijni' alone is ambiguous (adjective in "studijni program/plan/obor"
    # vs. noun shorthand in "Kde je studijni" → studijní oddělení). Anti-trigger
    # guards in `intent._slang_expand` skip the expansion when adjacent tokens
    # mark the adjective sense.
    'studijni': ['studijni oddeleni', 'studium@fai.utb.cz'],
}
# `deadline` anglicismus was trialed here on 2026-04-24 but reverted.
# Rationale: the `statnice` pattern works because `statnice` alone has
# ~zero token match in the corpus and the expansion supplies the primary
# keywords ("státní závěrečné zkoušky"). A query like "Kdy je deadline pro
# podání přihlášky?" already contains the primary keywords ("podání
# přihlášky"), so adding secondary synonyms ("termin", "lhuta", "do kdy")
# only dilutes the dense embedding toward general time-related chunks —
# empirically the target fell OUT of the 160-candidate pool. Keep the
# pattern reserved for triggers that expand from near-zero keyword match.

# Canonical document URL → list of slang aliases to mention in the link-list
# summary during chunking (see chunking._build_link_list_summary). Prepends
# a deterministic "Title, slangově {alias}, ..." clause to the summary so the
# CE reranker picks up the slang token as a lexical anchor when scoring
# informal queries against the chunk. Data enrichment (written into the
# chunk text before embedding/CE), NOT a retrieval-time heuristic.
#
# Acceptance-tested (2026-04-24, Jina v2 multilingual reranker):
#   "Co jsou statnice?"  CE 0.14 → 0.34  (≥ CE_ABS_FLOOR 0.20, ≥ target 0.30)
#   "Co jsou státnice?"  CE 0.15 → 0.37
#   "Kdy jsou státnice"  CE 0.08 → 0.26
#   "státní závěrečné zkoušky"  CE 0.68 → 0.69 (formal path unaffected)
#
# Schema policy (mirrors SLANG_EXPANSIONS): keys are exact URL strings that
# must correspond to an indexed chunk (verify via Qdrant scroll on `source`
# field). Adding an entry requires a reindex of the matching chunk.
SLANG_URL_ALIASES = {
    'https://fai.utb.cz/student/statni-zaverecne-zkousky/statni-zaverecne-zkousky-szz/': ['statnice'],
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

# Authority + recency prior — query-independent payload signal folded
# multiplicatively into RRF scores. Replaces PAGE_TYPE_BOOST and
# STALE_POST_PENALTY (deleted 2026-04-25): those were two narrow tie-break
# nudges; this is one structural prior firing for every candidate.
#
# `prior` is a weighted geometric mean of per-payload factors (computed in
# `backend/priors.py`):
#     prior = post_type^w_pt
#           * content_kind^w_ck
#           * url_depth^w_ud
#           * recency^w_rec
#           * page_category^w_cat
# scaled by an archive penalty, clipped to [0.1, 1.0]. Weights below sum
# to 1.0 — change one and rebalance the others, otherwise the implicit
# baseline (geom-mean = 0.5 for unknown signals) shifts.
#
# `prior` is folded into the RRF score as
#     adjusted = score * (1.0 + ALPHA_PRIOR * (prior - 0.5))
# so prior=0.5 is a no-op, prior=1.0 boosts by +ALPHA_PRIOR/2 (~+15 % at
# default 0.30), prior=0.1 demotes by ~−12 %. Magnitude bounded by design
# so a strongly relevant but low-prior chunk (e.g. fresh news on a
# matching keyword) still beats a marginal evergreen.
PRIOR_WEIGHT_POST_TYPE    = 0.30
PRIOR_WEIGHT_CONTENT_KIND = 0.25
PRIOR_WEIGHT_URL_DEPTH    = 0.20
PRIOR_WEIGHT_RECENCY      = 0.15
PRIOR_WEIGHT_CATEGORY     = 0.10
ALPHA_PRIOR               = 0.30
RECENCY_HALF_LIFE_DAYS    = 730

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
CHUNK_SCHEMA_VERSION   = 8    # bumped: text_weighted + sparse_weighted vector (Úkol 2 BM25F)
