#!/usr/bin/env python3
"""One-shot LLM drafter for FAQ canonical_answer fields.

Calls the production RAG pipeline (backend.rag_chatbot.chat) for each FAQ
canonical_question and writes the answer into the corresponding YAML.
Status stays 'needs_verification' — the user reviews each draft and
flips it to 'verified' per-FAQ.

Usage:
    python scripts/draft_faq_answers.py                  # draft all needs_verification
    python scripts/draft_faq_answers.py --force          # regenerate even verified
    python scripts/draft_faq_answers.py data/faq/foo.yaml  # specific file(s)
"""
import argparse
import datetime as _dt
import json as _json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from backend.ingest.faq_loader import load_faq_yaml, validate_payload

_FAQ_DIR = Path(__file__).resolve().parent.parent / "data" / "faq"

_NO_INFO_PHRASES = (
    "nemám v databázi dostatek informací",
    "nemám dostatek informací",
    "nemám informace",
    "v databázi není dostatek",
    "neznám odpověď",
)

_SCRAPED_DIR = Path(__file__).resolve().parent.parent / "backend" / "data" / "scraped"
_scraped_files = sorted(_SCRAPED_DIR.glob("utb-fai-*.json"))
_SCRAPED_JSON: Path | None = _scraped_files[-1] if _scraped_files else None
if _SCRAPED_JSON is None:
    print(
        f"WARN: no utb-fai-*.json under {_SCRAPED_DIR} — empty-content guard disabled",
        file=sys.stderr,
    )


_WHITESPACE_RE = re.compile(r'\s+')


def _source_urls_with_empty_content(urls: list[str]) -> list[str]:
    """Return source URLs whose scraped post_content is empty/missing."""
    if _SCRAPED_JSON is None or not urls:
        return []
    wanted = set(urls)
    seen = {u: False for u in urls}
    raw = _SCRAPED_JSON.read_text(encoding="utf-8")
    dec = _json.JSONDecoder()
    i = 0
    n = len(raw)
    while i < n:
        m = _WHITESPACE_RE.match(raw, i)
        if m:
            i = m.end()
        if i >= n:
            break
        obj, i = dec.raw_decode(raw, i)
        src = obj.get("_source", {})
        perm = src.get("permalink", "")
        if perm in wanted and (src.get("post_content") or "").strip():
            seen[perm] = True
    return [u for u, ok in seen.items() if not ok]


def _strip_zdroje(text: str) -> str:
    """Strip trailing **Zdroje:** citation block — YAML already has source_urls."""
    for marker in ("**Zdroje:**", "**Zdroje**", "\nZdroje:"):
        idx = text.find(marker)
        if idx != -1:
            return text[:idx].rstrip()
    return text.rstrip()


def draft_one(path: Path, force: bool = False) -> str:
    """Returns 'drafted (N chars)' / 'skipped (...)' / 'refused (...)'."""
    data = validate_payload(load_faq_yaml(path))
    if data.get("status") == "verified" and not force:
        return "skipped (verified)"
    if data.get("canonical_answer") and "TBD" not in data["canonical_answer"] and not force:
        return "skipped (already drafted)"

    empty = _source_urls_with_empty_content(list(data.get("source_urls", [])))
    if empty:
        print(f"   WARN: source_urls with empty post_content in scraped JSON: {empty}",
              file=sys.stderr)

    # Lazy import — chat() loads embedder + LLM warmup, ~7s
    from backend.rag_chatbot import chat
    answer, _ = chat(data["canonical_question"])
    answer = _strip_zdroje(answer)

    low = answer.lower()
    if any(phrase in low for phrase in _NO_INFO_PHRASES):
        return f"refused (no-info draft; first 80 chars: {answer[:80]!r})"

    data["canonical_answer"] = answer
    data["last_validated_at"] = _dt.date.today().isoformat()
    # status stays needs_verification — user flips after review
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    return f"drafted ({len(answer)} chars)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", type=Path,
                    help="YAML files to draft; default = all data/faq/*.yaml")
    ap.add_argument("--force", action="store_true",
                    help="Regenerate even if status=verified or canonical_answer already set")
    args = ap.parse_args()

    if not args.paths:
        args.paths = sorted(_FAQ_DIR.glob("*.yaml"))

    print(f"Drafting {len(args.paths)} FAQ canonical_answer fields...")
    for i, p in enumerate(args.paths, 1):
        print(f"\n[{i}/{len(args.paths)}] {p.name}")
        print(f"   Q: {validate_payload(load_faq_yaml(p))['canonical_question']}")
        try:
            status = draft_one(p, force=args.force)
            print(f"   -> {status}")
        except Exception as e:
            print(f"   ERROR: {type(e).__name__}: {e}")

    print("\nDone. Review each YAML and set status: verified for approved drafts.")
    print("   To find unverified: grep -l 'status: needs_verification' data/faq/*.yaml")


if __name__ == "__main__":
    main()
