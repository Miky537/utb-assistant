# TODO

## Study Programs

- [done] Scrape detail pages for each program (linked from the listing page) to get richer descriptions, course lists, career prospects, etc.
- [ ] Add those details into the artificial program chunks for better retrieval on specific questions (e.g. "what courses does Softwarové inženýrství have?")

## Pipeline

- [ ] Continue breaking `update_pipeline.py` into smaller modules (PDF processing, web content loading, chunking logic, etc.)
- [ ] **Language detection is broken for EN chunks (audit 2026-04-25, 50 chunks).** EN-URL chunks: **24 % have `payload.language != 'en'`** (6/25); **88 % have `detect_language(text) != 'en'`** (22/25). CS-web chunks: 0 % mismatch on both signals. Root causes: (a) `text_utils.detect_language` counts every Czech-diacritic char in the 4000-char sample (a single embedded CS metadata line dominates the score) and requires `english_score >= czech_score + 3` — short EN snippets containing any embedded CS strings get tagged 'cs'; (b) the source JSON itself ships some EN pages with `language='cs'` (likely from the WP scraper). Both signals are used downstream: `language` is read by `priors._is_en_content` (mitigated by the URL `/en/` substring check in the EN guard, which is reliable) and `lemmatize_text` is hard-coded to `lang='cs'` so the BM25 lemma vector for EN content is currently garbage. Same hard-coded `lang='cs'` also applies to the BM25F weighted leg added in Úkol 2 — EN content goes through the wrong analyser there too. Fix path: replace heuristic with a proper detector (langdetect / fasttext-cld), make `lemmatize_text` route to the right analyser per detected language, then incremental reindex of affected chunks.


## Sources
- At the moment, only UTB FAI page data is being used for chatbot. That unfortunatelly excludes info outside this page, for example info from moodle (such as info about state exam), info about dormitories and canteen.