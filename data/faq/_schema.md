# FAQ YAML schema

Required keys:
- `canonical_id` (string, stable slug like `faq_uradni_hodiny`)
- `canonical_question` (string, Czech)
- `canonical_answer` (string, markdown)
- `category` — one of: `kontakty`, `studium`, `stipendia`, `prvaci`
- `variants` (non-empty list of strings — paraphrases of canonical_question)
- `source_urls` (list of strings)
- `last_validated_at` (string, ISO date or `TBD`)
- `version` (integer, bump on schema changes)

Optional:
- `status` — `verified` | `needs_verification`

Edit `canonical_answer` and `source_urls` by hand. Run
`python scripts/generate_faq_variants.py data/faq/<file>.yaml` to
fill `variants` from qwen3:14b. The script is idempotent — your
manual variant edits are preserved across re-runs.
