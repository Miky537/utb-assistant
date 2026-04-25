# TODO

## Study Programs

- [done] Scrape detail pages for each program (linked from the listing page) to get richer descriptions, course lists, career prospects, etc.
- [ ] Add those details into the artificial program chunks for better retrieval on specific questions (e.g. "what courses does Softwarové inženýrství have?")

## Pipeline

- [ ] Continue breaking `update_pipeline.py` into smaller modules (PDF processing, web content loading, chunking logic, etc.)
- [ ] Verify `text_utils.detect_language` on a sample of 20 EN chunks. The 2026-04-25 priors sanity check hit a contact_card payload with `url=https://fai.utb.cz/en/?page_id=11764` but `language='cs'`. Likely cause: heuristic counts every Czech-diacritic char in the 4000-char sample (even a few dominate the score) and the EN threshold requires `english_score >= czech_score + 3` — short EN snippets containing any embedded CS strings get tagged 'cs'. Same field is also used hard-coded `lang='cs'` in `lemmatize_text`, so EN text is currently lemmatised as Czech (BM25 lemma vector for EN content is garbage). Relevant before Úkol 2 (BM25F): the weighted leg for EN content must not be lemmatised through simplemma cs.


## Sources
- At the moment, only UTB FAI page data is being used for chatbot. That unfortunatelly excludes info outside this page, for example info from moodle (such as info about state exam), info about dormitories and canteen.