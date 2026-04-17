# Plan: RAG Retrieval Quality Improvements

## Context

Analysis of the weakest areas of the FAI UTB RAG chatbot. Goal: best possible answers from LLM by improving what gets retrieved.

**Priority order** (by impact on answer quality):
1. Chunking — sentence-aware splitting with NLTK
2. Metadata filtering in search — use stored fields for Qdrant filters
3. Query expansion — strict JSON output or disable
4. HTML section structure — preserve headings during cleaning
5. BM25 lemmatization — lemmatize at index time, not query time
6. Cross-encoder performance — reduce RERANK_TOP_N from 40 to ~15-20
7. Hardcoded URLs — replace with stable JSON fields
8. Fallback behavior — soft warning instead of hard rejection
9. Intent detection cleanup — defer

---

## 1. Chunking: Sentence-Aware Splitting

### Current state (honest assessment)
- **NOT purely word-count** as initially stated. `chunk_text()` (text_utils.py:319-363) already:
  - Splits on `\n\n` (semantic blocks) first
  - Keeps blocks together until they exceed 200 words
  - Uses 20-word overlap between chunks
- **Real problem**: Within a single block >200 words, `_split_word_window()` (text_utils.py:115-126) does pure word-count splitting, which CAN break mid-sentence
- **Impact**: Only affects long paragraphs without double-newlines. Most web content has frequent `\n\n` breaks. PDFs are more affected.

### Proposed fix
Modify `_split_word_window()` to be sentence-aware using **NLTK sentence tokenizer**:
- Use `nltk.tokenize.sent_tokenize(text, language='czech')` (Punkt tokenizer)
- Accumulate sentences until approaching `chunk_size` words, then cut
- Fallback to current word-window if no sentence boundaries found (tables, lists)

### Why NLTK (not regex)
- Chunking runs **offline** during indexing — dependency size is irrelevant
- Czech has tricky abbreviations (doc., Ing., prof., č., tj.) that break regex-based splitting
- NLTK's Punkt tokenizer handles these edge cases well
- `pip install nltk` + `nltk.download('punkt_tab')` is lightweight

### Dependency
- Add `nltk` to requirements
- Download punkt_tab data on first run (or in install script)

### Files to modify
- `text_utils.py` — modify `_split_word_window()` (~15 lines changed)

### Risk
- Low. Only changes behavior for blocks >200 words with no `\n\n` breaks
- Overlap strategy stays the same
- All existing specialized paths (calendar, contacts, tables) are unaffected — they bypass `chunk_text()` entirely

### Requires re-index
- YES — `python update_pipeline.py --reset` after change

---

## 2. Metadata Filtering in Search

### Current state
- 25+ metadata fields are stored in Qdrant payload (tags, post_type, page_category, academic_year, is_news, is_archive, dates, etc.)
- **Almost none are used for search filtering.** Only:
  - `content_kind` for contact queries (search.py:93-96)
  - `source` for table row grouping (search.py:285-288)
- Tags, categories, dates, post_type, academic_year — all stored but ignored during retrieval

### Proposed filters (add to `search.py`)

#### a) News recency filter
When query doesn't mention specific dates/years, deprioritize old news:
- If `is_news == True` and `published_at` is >1 year old, apply score penalty or exclude
- Implementation: post-retrieval filter in `_apply_diversity_cap()` or new step after reranking

#### b) Archive page exclusion
- `is_archive == True` pages are index/listing pages with little content
- Filter them out unless query specifically asks for "archiv" or listing
- Implementation: add `must_not` filter to the main Qdrant query when `is_archive` detection is negative

#### c) Academic year scoping
- When `_extract_academic_year()` finds a year in the query (e.g., "2025/26"), add Qdrant filter: `academic_year_start == 2025`
- Already have `academic_year_start` in payload, just not filtering on it

#### d) Post type filtering for specific intents
- Contact queries: already filter `content_kind`. Could also add `post_type == 'contacts'`
- News queries (detected via "aktuality", "novinky"): filter `is_news == True`

### Files to modify
- `search.py` — add filters to `search_documents()` and `_search_contact_page()`
- `intent.py` — add `_query_asks_news()` detector (simple keyword check)

### Risk
- Medium. Over-filtering can hurt recall. Each filter should be tested individually.
- Academic year filter is tricky: some pages cover multiple years

### Does NOT require re-index

---

## 3. Query Expansion: Fix or Disable

### Current state
- `expand_query()` (intent.py:23-59) calls Ollama LLM with 5s timeout
- Only for queries <= 5 tokens
- Used only for dense embedding, not BM25
- Model (llama3.1 8B) often generates noise: "zde jsou synonyma...", meta-commentary

### Options

#### Option A: Strict JSON output (recommended)
Change the prompt to demand JSON array output:
```
Vrať JSON pole 3-5 českých synonym/related terms pro dotaz o FAI UTB.
Příklad: ["zápis", "registrace", "rozvrh"]
Dotaz: {query}
```
- Parse JSON, join with spaces, concatenate with original query
- If JSON parsing fails, use original query (no expansion)
- Reduces noise dramatically

#### Option B: Disable entirely
- Remove expansion, rely on dense retrieval + cross-encoder
- Simplest, removes 1-2s latency for short queries
- Risk: some short queries ("stipendium") benefit from expansion

### Recommendation: Option A first, measure with tests. If no improvement, switch to B.

### Files to modify
- `intent.py` — rewrite `expand_query()` prompt and parsing (~20 lines)

### Does NOT require re-index

---

## 4. HTML Section Structure

### Current state
- `content_sections` from the source JSON ARE used when available (chunking.py:214-251)
- Each section gets its own chunks with `section_heading` metadata
- **Real gap**: Many documents have no `content_sections` parsed (the JSON export may not include them for all pages)
- The HTML-to-markdown conversion in `clean_text()` (text_utils.py:27-61) strips all tags

### Proposed fix
Add lightweight heading extraction during text cleaning:
- Before stripping HTML, detect `<h2>`, `<h3>` tags
- Convert them to markdown-style `## Heading` markers
- These survive into the text and act as natural `\n\n` boundaries for chunk splitting
- The heading text becomes part of the chunk, improving both embedding and BM25

### Alternative: section-based chunking from headings
- Parse heading hierarchy, split text into sections
- Build `content_sections` dynamically when not provided by the JSON export
- More complex but gives proper `section_heading` metadata

### Files to modify
- `text_utils.py` — modify `clean_text()` to preserve heading structure (~10 lines)
- OR: add `_extract_sections_from_html()` helper for the alternative approach

### Risk
- Low for heading preservation approach
- Medium for section-based chunking (more complex, needs testing)

### Requires re-index
- YES

---

## 5. BM25 Lemmatization at Index Time

### Current state
- `_prepare_bm25_query()` (intent.py:82-131) lemmatizes the **query** using simplemma + hand-coded dict
- The **indexed text** is stored raw (no lemmatization)
- This is a workaround — query-side lemmatization can't fix all morphological mismatches

### Proposed fix
- During indexing, generate a `text_lemmatized` field using simplemma (Czech)
- Store it as an additional payload field in Qdrant
- Create a **second sparse vector** from the lemmatized text
- At query time, lemmatize the query and search against the lemmatized sparse vector
- Keep the original BM25 vector too (for exact matches)

### Files to modify
- `text_utils.py` — add `lemmatize_text()` helper
- `chunking.py` — generate `text_lemmatized` field per chunk
- `update_pipeline.py` — embed and store the lemmatized sparse vector
- `search.py` — add lemmatized BM25 prefetch alongside original

### Risk
- Medium. Doubles sparse index size. Need to test if it actually improves recall.
- simplemma lemmatization quality for Czech is decent but not perfect

### Requires re-index
- YES

---

## 6. Cross-Encoder Performance

### Current state
- `RERANK_TOP_N = 40` — cross-encoder scores 40 candidates per query
- With average chunk size ~200 words, that's ~8000 words per query
- This is a latency bottleneck, especially on CPU

### Proposed fix
- Reduce `RERANK_TOP_N` to **15-20** (already configurable via env var in config.py)
- Hybrid search (dense + sparse + RRF) should surface the best candidates in top 15-20
- Measure: run tests with RERANK_TOP_N=20, compare pass rate and latency

### Files to modify
- `config.py` — change default from `"40"` to `"20"`

### Risk
- Low if hybrid search quality is good. Test before committing.

### Does NOT require re-index

---

## 7. Hardcoded URLs in Authority/Intent

### Current state
- `authority.py` and `intent.py` contain hardcoded URL path patterns like `/studium/prijimaci-rizeni/`
- WordPress slugs can change (site restructure, plugin update)
- The source JSON has stable fields: `terms.category`, `post_parent`, `post_type`

### Proposed fix
- Replace URL-based authority matching with **JSON metadata matching**:
  - Use `page_category` (already derived from URL in `_page_category()`)
  - Use `post_type` field
  - Use `tags` field for topic classification
- Keep URL patterns as **fallback** only, not primary matching

### Files to modify
- `authority.py` — refactor authority page detection to use payload metadata
- `intent.py` — refactor `_query_targets_*()` functions
- May need to add category/tag-based payload indexes in Qdrant

### Risk
- Medium. Need to verify that JSON metadata coverage is sufficient for all authority pages.
- Some authority pages may not have the right tags/categories in the source data.

### Requires re-index
- Only if new payload indexes needed

---

## 8. Fallback Behavior: Soft Warning Instead of Hard Rejection

### Current state
- `MIN_CE_RELEVANCE = 0.15` — if best CE score < 0.15, query is rejected entirely
- Returns "Na tuto otázku nemám v databázi dostatek informací."
- **Problem**: Valid short/ambiguous queries can score below 0.15 and get rejected

### Proposed fix
- Instead of hard rejection at 0.15, introduce **two thresholds**:
  - `MIN_CE_CONFIDENT` (e.g., 0.15) — below this, add a confidence warning to the LLM prompt
  - `MIN_CE_REJECT` (e.g., 0.05) — below this, hard reject (truly irrelevant)
- When between the two thresholds: pass context to LLM but prepend a note like "Relevance kontextu je nízká — odpověz jen pokud máš dostatečné informace, jinak řekni že nemáš dost informací."
- This lets the LLM decide borderline cases instead of a rigid threshold

### Files to modify
- `config.py` — add `MIN_CE_CONFIDENT` constant
- `search.py` or `rag_chatbot.py` — implement two-tier logic

### Risk
- Low. Strictly more permissive than current behavior. Worst case: LLM still says "nemám informace" but now with context to check against.

### Does NOT require re-index

---

## 9. Intent Detection: Embedding Anchors (Defer)

### Why defer
- Current regex + embedding hybrid works for existing use cases
- High effort, low marginal improvement
- Revisit when new intent categories are needed

---

## Implementation Order

### Phase 1 (quick wins, no re-index needed)
1. **Cross-encoder performance** — reduce RERANK_TOP_N default (~5 min, measure immediately)
2. **Query expansion** — fix prompt to JSON output (~20 min)
3. **Fallback behavior** — soft warning instead of hard rejection (~30 min)
4. **Metadata filtering** — add archive exclusion + academic year scoping (~1 hour)

### Phase 2 (requires re-index)
5. **Sentence-aware chunking** — NLTK sent_tokenize in `_split_word_window()` (~30 min)
6. **HTML heading preservation** — modify `clean_text()` (~30 min)
7. **BM25 lemmatization** — index-time lemmatization + dual sparse vectors (~2 hours)
   → Single re-index after all three: `python update_pipeline.py --reset`

### Phase 3 (refactor, after measuring)
8. **Hardcoded URLs** — replace with metadata matching (~1 hour, needs data audit first)

### Phase 4 (defer)
9. Intent detection cleanup — only if needed

---

## Verification

After each phase:
```bash
python test_retrieval.py --full --log
```

Compare test pass rates and latency between phases to measure impact.

For cross-encoder tuning (Phase 1):
```bash
# Baseline
python test_retrieval.py --full --log
# Then with reduced rerank
set RERANK_TOP_N=20 && python test_retrieval.py --full --log
```

For Phase 2 (re-index):
```bash
python update_pipeline.py --reset
python test_retrieval.py --full --log
```

---

## Doubts and Open Questions

1. **Academic year filter**: Some chunks cover multiple years (e.g., "studijní plán 2024/25 a 2025/26"). Strict filtering would miss these. Filter only when confidence is high (exact year mention in query).

2. **Query expansion JSON**: The 8B model may still struggle with JSON format. Need to test — if it fails >30% of the time, just disable expansion entirely.

3. **Archive exclusion**: Need to verify what `is_archive` actually catches. Check a sample of archive-flagged pages before enabling the filter.

4. **BM25 lemmatized index**: Doubles sparse storage. Need to measure whether it actually improves recall vs the current query-side-only approach. If marginal, skip.

5. **Hardcoded URL replacement**: Need to audit which authority pages have proper tags/categories in the source JSON. If metadata coverage is spotty, URL patterns remain the safer option (just add them to config as constants instead of inline strings).

6. **Soft rejection thresholds**: The two-tier approach (warn vs reject) needs careful threshold tuning. Too low a reject floor → LLM hallucinates from weak context. Start conservative (reject=0.08, warn=0.15) and tune from test results.
