# html_table_group Recall Recovery Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Lift `html_table_group` recall on the synthetic eval set from **62.5 %** (10/16 passing, Sprint 15 measurement) to **≥ 90 %** (≥ 15/16 passing) while keeping the production retrieval path Core-rule-compliant (payload metadata + structural properties only — no per-URL/per-query nudges).

**Architecture:** Tables on `fai.utb.cz` are currently chunked as one **`html_table_group`** chunk per table when `row_count ≤ TABLE_GROUP_MAX_ROWS=15` (see `backend/ingest/chunking.py:567`), otherwise per-row as `html_table_row`. The synthetic-eval failure mode is that ~80 % of `html_table_group` questions target one specific row inside a multi-row table (a habilitace candidate, an office-hours timeslot, a sekretářka by program acronym, a door number), so the group chunk forces the CE to do row-disambiguation on a 1-of-N basis. The fix is to **always emit per-row sibling chunks alongside the group chunk** for multi-row HTML tables — the group chunk remains the answer for table-level queries ("Kdy jsou úřední hodiny?"), and the per-row siblings give row-specific queries a directly-matched chunk. Mirrors the existing `pdf_table_row` pattern (60,716 chunks in the index, proven over Sprint 9-13).

**Tech Stack:** Python 3.12, Qdrant 1.13.6, BGE-M3 dense + Qdrant BM25 sparse + jinaai/jina-reranker-v2-base-multilingual. The change is **chunking + reindex only** — no code changes to `search.py`, `priors.py`, or the LLM layer.

---

## File Structure

**Modified:**
- `backend/ingest/chunking.py:540-645` — `_build_document_chunks` HTML-table branch. Add hybrid emission for multi-row tables.
- `backend/ingest/chunking.py:84-150` — `_build_anchor_sentence`. Add `'html_table_row'` content-kind variant so the per-row anchor carries title + table_section + parent breadcrumb context.
- `backend/constants.py:9` — bump `CHUNK_SCHEMA_VERSION` 11 → 12 to force a full reindex on next `update_pipeline.py --reset` run.
- `backend/docs/EVAL_RESULTS.md` — append Sprint 17 row.
- `backend/docs/Architecture.md` §4 — document the hybrid emission in the chunking-strategy section.
- `backend/docs/Architecture.md` §14 — mark item 5 ("Per-row chunking for `html_table_group`") as done.

**Created:**
- `backend/eval/diag_html_table_group.py` — probe script: runs the 16 `html_table_group` synthetic questions through `search_documents`, prints which fail, and dumps the top-5 retrieved chunks per failure so we can see what beat the correct row.
- `backend/tests/test_chunking_html_table_hybrid.py` — pytest fixtures + unit tests for the new hybrid-emission branch.
- `backend/docs/plans/2026-05-15-html-table-group-recovery.md` — this plan.

---

## Pre-flight (do once, before Task 1)

- [ ] **GPU readiness check** — see memory entry `feedback_gpu_verify_before_eval`. Run:
  ```bash
  .venv/bin/python -c "import torch; print(f'cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
  ```
  Expected: `cuda=True dev=NVIDIA L4`. If `cuda=False`, see memory entry `project_gpu_driver_fragile` (reload nvidia module before continuing — a silent CPU fallback poisons eval numbers).

- [ ] **Confirm baseline Sprint-15 number is still current.** Run the html_table_group synth subset against production:
  ```bash
  .venv/bin/python -c "
  import json
  from backend.search import search_documents
  from backend.eval.run_synthetic_eval import _source_matches
  qs = json.load(open('backend/eval/synthetic_questions.json'))
  htg = [q for q in qs if q.get('content_kind') == 'html_table_group']
  ok = 0
  for q in htg:
      docs = search_documents(q['question'])
      if any(_source_matches(d, q.get('source','')) for d in docs[:15]):
          ok += 1
      else:
          print(f'FAIL: {q[\"question\"][:80]}  expected={q.get(\"source\",\"\")[:60]}')
  print(f'{ok}/{len(htg)} = {100*ok/len(htg):.1f}%')
  "
  ```
  Expected: ≥ 60 %. Record the exact number — that's the start-of-sprint baseline. If significantly above 62.5 %, the regression may have already partially self-healed (e.g. via Sprint 16 priors cleanup) and the bar is reset.

---

### Task 1: Failure-mode diagnostic

**Files:**
- Create: `backend/eval/diag_html_table_group.py`

- [ ] **Step 1: Write the probe script**

```python
#!/usr/bin/env python3
"""Probe: which html_table_group synthetic questions fail and why?

Runs the 16 synthetic questions whose ground-truth content_kind is
html_table_group, prints pass/fail, and for each failure dumps the top-5
retrieved chunks (title, content_kind, url, CE score, first 120 chars of
text) so the diagnosis includes WHAT beat the correct row.

Usage:
    .venv/bin/python backend/eval/diag_html_table_group.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import warnings
warnings.filterwarnings("ignore")
from backend.search import search_documents
import backend.search as _s
_s.VERBOSE = False
from backend.eval.run_synthetic_eval import _source_matches


def main():
    qs = json.load(open("backend/eval/synthetic_questions.json"))
    htg = [q for q in qs if q.get("content_kind") == "html_table_group"]
    print(f"Probing {len(htg)} html_table_group synthetic questions\n")

    fails = []
    for i, q in enumerate(htg, 1):
        docs = search_documents(q["question"])
        hit = any(_source_matches(d, q.get("source", "")) for d in docs[:15])
        status = "PASS" if hit else "FAIL"
        print(f"[{i:2d}] {status}  {q['question'][:100]}")
        if not hit:
            fails.append((q, docs))

    print(f"\n{len(htg) - len(fails)}/{len(htg)} passing ({100 * (len(htg) - len(fails)) / len(htg):.1f}%)\n")

    print("=" * 80)
    print("FAILURE DETAILS")
    print("=" * 80)
    for q, docs in fails:
        print(f"\nQ: {q['question']}")
        print(f"  expected source: {q.get('source', '')}")
        print(f"  top-5 retrieved:")
        for j, d in enumerate(docs[:5], 1):
            url = d.get("url") or d.get("source") or ""
            print(
                f"    [{j}] kind={d.get('content_kind', '')[:18]:<18s}  "
                f"score={d.get('score', 0):.3f}  url={url[:70]}"
            )
            print(f"        text={(d.get('text') or '')[:120]!r}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it and capture the output**

```bash
.venv/bin/python backend/eval/diag_html_table_group.py 2>&1 | tee test_logs/diag_html_table_group_$(date +%d-%m-%Y-%H-%M).log
```

Expected: prints PASS/FAIL for 16 questions, then a per-failure block listing top-5 retrievals. The log is the input to the next step.

- [ ] **Step 3: Categorise the failures** by reading the log. For each failure, write a one-line classification into a comments-only file `backend/docs/plans/2026-05-15-html-table-group-recovery.notes.md`. Suggested buckets (refine after reading the log):

  - **`row-needle-in-table`** — correct table is retrieved but as `html_table_group`, and the specific row's signal is drowned out by the surrounding table rows. Fix path: per-row chunks should outrank in CE.
  - **`wrong-table-selected`** — a different table was retrieved entirely. Fix path: per-row chunks with stronger anchor may help, but the gap might be a chunking or anchor problem on the source table itself.
  - **`source-not-html-table-group`** — eval question expects a `contact_card` or `html_table_row` ground truth, mislabelled. Fix path: re-label in `synthetic_questions.json` (out-of-scope here).
  - **`refusal`** — `MIN_CE_REJECT` floor cut all results. Fix path: depends on score floor, not chunking.

- [ ] **Step 4: Commit the probe + notes**

```bash
git add backend/eval/diag_html_table_group.py backend/docs/plans/2026-05-15-html-table-group-recovery.notes.md
git commit -m "diag(retrieval): html_table_group failure-mode probe + notes"
```

---

### Task 2: Decide & document the chunking strategy

The plan assumes **hybrid emission** (always emit `html_table_group` + per-row `html_table_row` siblings for tables with ≥ 2 rows). Confirm before implementing.

- [ ] **Step 1: Read the diagnostic notes from Task 1.** If ≥ 75 % of failures are `row-needle-in-table`, the hybrid approach is the right call. If they're dominated by `wrong-table-selected`, the chunking change alone won't fix it — open a follow-up plan for the anchor or BM25F weighting before continuing.

- [ ] **Step 2: Decide threshold semantics.** Two options:
  - **2a — Always emit siblings:** every multi-row table gets a `html_table_group` chunk AND N `html_table_row` chunks. Simplest, doubles index size for multi-row tables. Total index growth: ~1-2 K new chunks (currently 171 group + 468 row = 639 table chunks; estimate +700-900 row siblings on tables that today emit only a group).
  - **2b — Threshold-based:** emit siblings only when `row_count ≥ ROW_SIBLING_THRESHOLD` (e.g. 4). Below threshold, group chunk is already row-specific enough for the CE to disambiguate.

  Default decision: **2a (always emit siblings for ≥ 2 rows)**, because (i) the implementation is shorter, (ii) the index growth is modest, (iii) the CE arbiter at pool 80 handles redundancy well (Sprint 15 proved this).

- [ ] **Step 3: Write the design note into Architecture.md §4** (do this before code so the docs lead the change). Insert a short subsection titled "HTML table emission (Sprint 17)" describing: condition (multi-row HTML table), emitted chunks (1 group + N row siblings), payload-key (`content_kind='html_table_row'`, `table_index`, `row_index`), what the row chunk contains (anchor + table_section + header + row body).

- [ ] **Step 4: Commit the docs-first change**

```bash
git add backend/docs/Architecture.md
git commit -m "docs(arch): document Sprint-17 html_table_group hybrid emission"
```

---

### Task 3: Anchor variant for row-level chunks

Per-row HTML chunks currently inherit only `_build_chunk_prefix(doc, extra_lines)` — they don't get an anchor sentence. The anchor is what gives the dense embedding a parent-breadcrumb signal. Add a `'html_table_row'` branch to `_build_anchor_sentence`.

**Files:**
- Modify: `backend/ingest/chunking.py:84-150`
- Test: `backend/tests/test_chunking_html_table_hybrid.py`

- [ ] **Step 1: Write the failing unit test first**

```python
# backend/tests/test_chunking_html_table_hybrid.py
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

from backend.ingest.chunking import _build_anchor_sentence


def test_html_table_row_anchor_has_table_section_and_parent():
    doc = {
        "title": "Habilitační řízení",
        "url": "https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/organy-fakulty/vedecka-rada/habilitacni-rizeni/",
    }
    anchor = _build_anchor_sentence(
        doc, content_kind="html_table_row", table_section="Ukončená řízení"
    )
    # Must mention title, the section label, and the parent breadcrumb
    # ("vedecka-rada" → "Vědecká rada" via _url_breadcrumb)
    assert "Habilitační řízení" in anchor
    assert "Ukončená řízení" in anchor
    assert "Vědecká rada" in anchor or "vedecka-rada" in anchor.lower()
    # Must NOT contain the office-hours Q-form
    assert "otevřeno" not in anchor.lower()


def test_html_table_row_anchor_without_section_falls_back():
    doc = {
        "title": "Úřední hodiny studijního oddělení",
        "url": "https://fai.utb.cz/studium/studijni-oddeleni/uredni-hodiny/",
    }
    # No table_section → should still produce a non-empty anchor that
    # carries title + parent context
    anchor = _build_anchor_sentence(doc, content_kind="html_table_row")
    assert anchor
    assert "Úřední hodiny studijního oddělení" in anchor


def test_html_table_group_unchanged_for_hours():
    # Regression: don't break the Sprint-4 office-hours Q-form (it's a
    # documented Core-rule exception, see CLAUDE.md Known limitations).
    doc = {
        "title": "Úřední hodiny studijního oddělení",
        "url": "https://fai.utb.cz/studium/studijni-oddeleni/uredni-hodiny/",
    }
    anchor = _build_anchor_sentence(doc, content_kind="html_table_group")
    assert "otevřeno" in anchor.lower() or "otevír" in anchor.lower()
```

- [ ] **Step 2: Run the test, confirm it fails**

```bash
.venv/bin/python -m pytest backend/tests/test_chunking_html_table_hybrid.py -v
```

Expected: 3 tests, all FAIL (`content_kind='html_table_row'` not yet handled in `_build_anchor_sentence`; current behaviour falls into the default `html_table_group` branch which emits an office-hours Q-form for the hours fixture but a generic descriptive form for habilitace — the office-hours assertion may pass, the habilitace one will fail because there's no `'html_table_row'` branch yet).

- [ ] **Step 3: Implement the `'html_table_row'` branch**

Edit `backend/ingest/chunking.py:_build_anchor_sentence`. After the existing `('web_page', 'html_text')` branch, add:

```python
    if content_kind == 'html_table_row':
        # Row-level chunks inside a multi-row HTML table. The row text
        # itself carries the cell values; the anchor should carry the
        # table identity (title + section_label) and the parent context
        # so dense + BM25F have a stable lexical hook regardless of
        # which row is queried.
        section_label = (table_section or '').strip()
        if section_label:
            return (
                f"Řádek tabulky „{section_label}“ — {title} ({parent}). "
                f"Údaj z tabulky „{section_label}“ na stránce „{title}“ v rámci "
                f"{parent} Fakulty aplikované informatiky (FAI) UTB ve Zlíně."
            )
        return (
            f"Řádek tabulky — {title} ({parent}). "
            f"Údaj z tabulky na stránce „{title}“ v rámci {parent} "
            f"Fakulty aplikované informatiky (FAI) UTB ve Zlíně."
        )
```

Place it before the existing `title_lower = title.lower()` line so it doesn't accidentally fall into the office-hours Q-form (which is gated on title keywords intended for `html_table_group`).

- [ ] **Step 4: Run the tests, confirm they pass**

```bash
.venv/bin/python -m pytest backend/tests/test_chunking_html_table_hybrid.py -v
```

Expected: 3/3 PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/ingest/chunking.py backend/tests/test_chunking_html_table_hybrid.py
git commit -m "feat(chunking): html_table_row anchor variant — Sprint 17 prep"
```

---

### Task 4: Hybrid emission in `_build_document_chunks`

**Files:**
- Modify: `backend/ingest/chunking.py:560-645` (HTML-table emission branch)
- Test: `backend/tests/test_chunking_html_table_hybrid.py`

- [ ] **Step 1: Add failing tests for hybrid emission**

Append to `backend/tests/test_chunking_html_table_hybrid.py`:

```python
def _make_html_table_doc(num_rows: int, title: str = "Habilitační řízení"):
    """Fixture: an HTML doc with a single table of `num_rows` rows."""
    rows = [
        {
            "row_index": i,
            "labeled_text": f"Kandidát {i}: doc. Test{i} | Obor: Testovací | Datum: 1.1.202{i}",
            "text": f"Test{i} 1.1.202{i}",
        }
        for i in range(num_rows)
    ]
    return {
        "title": title,
        "url": f"https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/organy-fakulty/vedecka-rada/{title.lower().replace(' ', '-')}/",
        "source": "...",
        "source_type": "web",
        "document_kind": "page",
        "text": "...",
        "tables": [
            {
                "table_index": 0,
                "header_text": "Hlavička",
                "section": "Ukončená řízení",
                "rows": rows,
                "markdown_table": f"| col |\n| --- |\n" + "\n".join(f"| Test{i} |" for i in range(num_rows)),
            }
        ],
    }


def test_hybrid_emits_group_plus_row_siblings_for_multi_row_table():
    from backend.ingest.chunking import _build_document_chunks

    doc = _make_html_table_doc(num_rows=5)
    chunks = _build_document_chunks(doc)
    kinds = [c["meta"]["content_kind"] for c in chunks]
    # Hybrid: exactly one group chunk + N row chunks
    assert kinds.count("html_table_group") == 1
    assert kinds.count("html_table_row") == 5
    # Row chunks must carry row_index from their source row
    row_chunks = [c for c in chunks if c["meta"]["content_kind"] == "html_table_row"]
    assert sorted(c["meta"]["row_index"] for c in row_chunks) == [0, 1, 2, 3, 4]


def test_single_row_table_emits_only_group():
    from backend.ingest.chunking import _build_document_chunks

    doc = _make_html_table_doc(num_rows=1)
    chunks = _build_document_chunks(doc)
    kinds = [c["meta"]["content_kind"] for c in chunks]
    # Single-row table — group chunk is already row-specific
    assert kinds.count("html_table_group") == 1
    assert kinds.count("html_table_row") == 0


def test_row_chunk_text_contains_anchor_and_row_body():
    from backend.ingest.chunking import _build_document_chunks

    doc = _make_html_table_doc(num_rows=3)
    chunks = _build_document_chunks(doc)
    row_chunks = [c for c in chunks if c["meta"]["content_kind"] == "html_table_row"]
    assert len(row_chunks) == 3
    for c in row_chunks:
        # The row body must be present in the chunk text
        assert "Kandidát" in c["text"]
        # The anchor must be present (Řádek tabulky from Task 3)
        assert "Řádek tabulky" in c["text"]
        # The table_section payload must be propagated
        assert c["meta"].get("table_section", "") == "Ukončená řízení"
```

- [ ] **Step 2: Run the tests, confirm they fail**

```bash
.venv/bin/python -m pytest backend/tests/test_chunking_html_table_hybrid.py -v
```

Expected: existing 3 pass, new 3 fail (`html_table_row` count is 0 for the multi-row fixture because the current branch only emits siblings when `row_count > TABLE_GROUP_MAX_ROWS=15`).

- [ ] **Step 3: Implement hybrid emission**

Edit `backend/ingest/chunking.py` around line 566. Replace the `if is_web and len(rows) <= TABLE_GROUP_MAX_ROWS:` branch so it:
- Always emits the `html_table_group` chunk when `row_count ≥ 1` (drop the `≤ TABLE_GROUP_MAX_ROWS` gate — large tables today fall through to per-row only; with hybrid emission we want group present too as a "table exists" anchor).
- Always emits per-row `html_table_row` siblings when `row_count ≥ 2`.

```python
        is_web = doc.get('source_type') != 'pdf'
        if is_web:
            rows_body = table.get('markdown_table') or '\n'.join(
                row.get('labeled_text') or row.get('text', '')
                for row in rows
                if row.get('labeled_text') or row.get('text', '')
            )
            # Group chunk — always emitted, table-level identity.
            anchor_group = _build_anchor_sentence(
                doc, content_kind='html_table_group', table_section=table_section,
            )
            group_text = clean_text(
                '\n\n'.join(part for part in (
                    _build_chunk_prefix(doc, extra_lines),
                    anchor_group,
                    rows_body,
                ) if part),
                preserve_lines=True,
                keep_pipes=True,
            )
            if group_text:
                weighted_group_body = '\n'.join(
                    part for part in (anchor_group, rows_body) if part
                )
                raw_chunks.append({
                    'suffix': f"table_{table.get('table_index', 0)}_group",
                    'text': group_text,
                    'text_weighted': _build_weighted_text(
                        doc, weighted_group_body, section_heading=table_section,
                    ),
                    'meta': {
                        'content_kind': 'html_table_group',
                        'table_index': table.get('table_index', 0),
                        'table_header': header_text[:200],
                        'table_section': table_section[:120],
                        'row_count': len(rows),
                    },
                })
            # Row siblings — emitted for multi-row tables only. Each row
            # carries the row body + a row-level anchor that names the
            # table title and section. Mirrors the pdf_table_row pattern
            # already proven over 60 K chunks.
            if len(rows) >= 2:
                anchor_row = _build_anchor_sentence(
                    doc, content_kind='html_table_row', table_section=table_section,
                )
                for row in rows:
                    row_body = row.get('labeled_text') or row.get('text', '')
                    if not row_body:
                        continue
                    row_text = clean_text(
                        '\n\n'.join(part for part in (
                            _build_chunk_prefix(doc, extra_lines),
                            anchor_row,
                            row_body,
                        ) if part),
                        preserve_lines=True,
                        keep_pipes=True,
                    )
                    if row_text:
                        raw_chunks.append({
                            'suffix': f"table_{table.get('table_index', 0)}_row_{row.get('row_index', 0)}",
                            'text': row_text,
                            'text_weighted': _build_weighted_text(
                                doc,
                                '\n'.join(part for part in (anchor_row, row_body) if part),
                                section_heading=table_section,
                            ),
                            'meta': {
                                'content_kind': 'html_table_row',
                                'table_index': table.get('table_index', 0),
                                'table_header': header_text[:200],
                                'table_section': table_section[:120],
                                'row_index': row.get('row_index', 0),
                            },
                        })
        else:
            for row in rows:
                kind     = 'pdf_table_row' if doc.get('source_type') == 'pdf' else 'html_table_row'
                row_body = row.get('labeled_text') or row.get('text', '')
                suffix   = f"table_{table.get('table_index', 0)}_row_{row.get('row_index', 0)}"
                meta     = {
                    'content_kind': kind,
                    'table_index':  table.get('table_index', 0),
                    'table_header': header_text[:200],
                    'row_index':    row.get('row_index', 0),
                }
                # ... (unchanged study-plan and generic row paths below) ...
```

**Note for the engineer:** keep the existing PDF / study-plan branch (the `else:` block) verbatim — the change is only in the `is_web` branch. The previous `TABLE_GROUP_MAX_ROWS=15` gate disappears for web tables; now web always gets a group, and large web tables get both a group and N row siblings instead of just N row siblings. `TABLE_GROUP_MAX_ROWS` becomes a stale constant — leave it in `constants.py` with a `# Sprint-17 retired: kept for compatibility` comment, or remove it (decide once nothing else references it: `grep TABLE_GROUP_MAX_ROWS backend/` should return only the constants definition itself after the edit).

- [ ] **Step 4: Run the tests, confirm they pass**

```bash
.venv/bin/python -m pytest backend/tests/test_chunking_html_table_hybrid.py -v
```

Expected: 6/6 PASS.

- [ ] **Step 5: Bump CHUNK_SCHEMA_VERSION**

```bash
.venv/bin/python -c "
import re
path = 'backend/constants.py'
text = open(path).read()
text = re.sub(r'(CHUNK_SCHEMA_VERSION\s*=\s*)11', r'\g<1>12', text)
open(path, 'w').write(text)
"
grep '^CHUNK_SCHEMA_VERSION' backend/constants.py
```

Expected: `CHUNK_SCHEMA_VERSION = 12`. The bump forces `update_pipeline.py --reset` to drop and rebuild the collection (see `backend/ingest/update_pipeline.py` — it gates on schema-version match).

- [ ] **Step 6: Commit**

```bash
git add backend/ingest/chunking.py backend/constants.py backend/tests/test_chunking_html_table_hybrid.py
git commit -m "feat(chunking): Sprint 17 — html_table_group hybrid emission (group + row siblings)"
```

---

### Task 5: Reindex

This is offline work — the chat API continues serving the old index until you switch. **Don't `--reset` the production collection until Task 6 has confirmed the new index is healthier**, otherwise a regression strands the user.

- [ ] **Step 1: Pre-flight checks**

```bash
# Qdrant up?
curl -sS http://127.0.0.1:6333/collections | head -c 200
# BGE API up?
curl -sS http://127.0.0.1:8000/health | head -c 200
# GPU free?
.venv/bin/python -c "import torch; print(torch.cuda.mem_get_info()[0] / 1e9, 'GB free')"
```

Expected: Qdrant returns `{"result":{"collections":...},"status":"ok",...}`; BGE returns `{"status":"ok",...}`; GPU has ≥ 4 GB free. If GPU is contended, stop the chat API (`sudo systemctl stop fai-chat-api`) and retry — the reindex needs the L4.

- [ ] **Step 2: Reindex to a *new* collection name first** (rehearsal)

Add a tiny one-off override so the reindex writes to `fai_utb_bge_sprint17` instead of `fai_utb_bge`:

```bash
COLLECTION_NAME_OVERRIDE=fai_utb_bge_sprint17 .venv/bin/python -u backend/ingest/update_pipeline.py --reset 2>&1 | tee test_logs/reindex_sprint17_rehearsal_$(date +%d-%m-%Y-%H-%M).log
```

If `COLLECTION_NAME_OVERRIDE` is not currently supported, add a one-line shim in `backend/config.py` before this step:

```python
COLLECTION_NAME = os.getenv("COLLECTION_NAME_OVERRIDE", COLLECTION_NAME)
```

(commit that shim separately — it's a 1-line ops affordance that's useful beyond this sprint).

Expected: ~45-75 min wall clock (BGE-M3 API throughput-bound), depending on how many tables get expanded. Watch for `chunks_built` in the log — should be ≥ 104,243 + (estimate 800-1500 new row siblings). If the number falls short of baseline, something is filtering chunks that previously got through; stop and investigate before continuing.

- [ ] **Step 3: Validate the rehearsal collection**

```bash
.venv/bin/python -c "
from qdrant_client import QdrantClient
c = QdrantClient(host='127.0.0.1', port=6333)
info = c.get_collection('fai_utb_bge_sprint17')
print(f'points: {info.points_count}')
# content_kind counts
counts = {}
offset = None
while True:
    pts, offset = c.scroll(collection_name='fai_utb_bge_sprint17', limit=2000, offset=offset, with_payload=['content_kind'], with_vectors=False)
    for p in pts:
        ck = p.payload.get('content_kind','')
        counts[ck] = counts.get(ck,0)+1
    if offset is None or not pts:
        break
for k,v in sorted(counts.items(), key=lambda x:-x[1]):
    print(f'  {k:<20s} {v}')
"
```

Expected: `html_table_row` count rises from **468** (Sprint 15 baseline) to **~1200-1900**; `html_table_group` stays near **171** (one per table — the group is now emitted unconditionally for HTML tables, so it may also rise slightly if some large tables were previously omitting it).

- [ ] **Step 4: Eval the rehearsal collection**

```bash
COLLECTION_NAME_OVERRIDE=fai_utb_bge_sprint17 .venv/bin/python backend/eval/diag_html_table_group.py 2>&1 | tee test_logs/diag_html_table_group_post_$(date +%d-%m-%Y-%H-%M).log
```

Expected: ≥ 14/16 passing (≥ 87.5 %); aim for 15-16/16.

- [ ] **Step 5: Full regression eval against rehearsal**

```bash
COLLECTION_NAME_OVERRIDE=fai_utb_bge_sprint17 .venv/bin/python -u backend/eval/compare_variants.py --log 2>&1 | tee test_logs/compare_sprint17_rehearsal_$(date +%d-%m-%Y-%H-%M).log
```

Expected: Para CS ≥ Sprint 15 baseline ± 2 pp, Synth overall ≥ Sprint 15 baseline ± 2 pp, `html_table_group` and `html_table_row` per-kind both ≥ 90 %. **No category may regress > 3 pp** without an explicit decision to ship anyway.

---

### Task 6: Iterate or ship

- [ ] **Step 1: If `html_table_group` ≥ 90 % AND no other kind regressed > 3 pp** — proceed to ship (Task 7).

- [ ] **Step 2: If `html_table_group` < 90 %** — re-run the diagnostic on the rehearsal collection:

  ```bash
  COLLECTION_NAME_OVERRIDE=fai_utb_bge_sprint17 .venv/bin/python backend/eval/diag_html_table_group.py
  ```

  Classify the remaining failures:
  - **Anchor too weak** (correct row chunk in top-80 RRF but loses CE) → try stronger row anchor (Task 3 alt: include the first 1-2 row column values in the anchor for high-signal columns like person-name or program-acronym). Iterate from Task 3 step 3.
  - **BM25F leg under-weighting row body** → bump the row-body weight in `_build_weighted_text` for `content_kind='html_table_row'`. Iterate from Task 4.
  - **Wrong table selected** (e.g. retrieved Habilitační vs Profesorské řízení) → out of scope, file as Sprint 18 follow-up; do not pad the anchor with negative keywords (that's a per-query heuristic and Core-rule-forbidden).

- [ ] **Step 3: If another kind regressed > 3 pp** — diagnose with `tools/diagnose_query.py` on a representative failing query. Common cause: the new `html_table_row` siblings cannibalise CE budget from `pdf_table_row` for boundary queries. Fix path: increase `RERANK_TOP_N` (currently 80 — try 100, verify TTFT stays within the +500 ms budget per the user-preference memory).

---

### Task 7: Ship to production

- [ ] **Step 1: Swap the production collection**

The simplest swap is rename-then-recreate via Qdrant API — but Qdrant 1.13 doesn't support collection rename. Use the reindex pipeline against the live collection name:

```bash
# Stop the chat API so the index can be rebuilt without serving stale results
sudo systemctl stop fai-chat-api
.venv/bin/python -u backend/ingest/update_pipeline.py --reset 2>&1 | tee test_logs/reindex_sprint17_prod_$(date +%d-%m-%Y-%H-%M).log
# Smoke-test
.venv/bin/python backend/eval/diag_html_table_group.py
# Restart
sudo systemctl start fai-chat-api
sleep 5
curl -sS http://127.0.0.1:8001/readyz
```

Expected: same chunk-count distribution as the rehearsal collection; `readyz` returns 200.

- [ ] **Step 2: Drop the rehearsal collection**

```bash
.venv/bin/python -c "
from qdrant_client import QdrantClient
QdrantClient(host='127.0.0.1', port=6333).delete_collection('fai_utb_bge_sprint17')
print('rehearsal collection dropped')
"
```

- [ ] **Step 3: Append the Sprint 17 row to `backend/docs/EVAL_RESULTS.md`**

In the **A/B běhy** section, append a row with: date, commit hash, Para(CS), Para(EN), Synth, log path, and per-kind `html_table_group` / `html_table_row` numbers in the Note column. Memory entry `feedback_eval_progress_updates` applies — verify the log was kept intact for thesis-trail use.

- [ ] **Step 4: Update Architecture.md**

In §14 mark item 5 ("Per-row chunking for `html_table_group`") as done with a backreference to this plan and the EVAL_RESULTS row. In §4 keep the design note from Task 2 step 3 (it's now describing shipped behaviour, not future work).

- [ ] **Step 5: Commit + push**

```bash
git add backend/docs/EVAL_RESULTS.md backend/docs/Architecture.md
git commit -m "docs(eval+arch): Sprint 17 — html_table_group hybrid emission shipped (X.X% → Y.Y%)"
git push
```

---

## Self-Review Notes

- **Spec coverage:** every part of the goal ("62.5 % → 90 %+") has at least one Task that moves the needle. Task 1 diagnoses, Tasks 3-4 implement, Task 5 measures, Task 6 iterates, Task 7 ships.
- **Placeholder scan:** no TODOs, no "implement later", no references to undefined symbols. The `content_kind='html_table_row'` branch in `_build_anchor_sentence` is defined in Task 3 and used in Task 4.
- **Type consistency:** payload keys (`content_kind`, `table_index`, `table_section`, `row_index`, `row_count`, `table_header`) match across Tasks 3-4 and the Task 5 verification script.
- **Risk callouts:** Task 5 step 5 has the regression guard (no kind > 3 pp regression). Task 6 step 3 anticipates CE-budget cannibalisation. Task 7 step 1 takes the chat API down for the swap (10-15 min downtime expected) — this is acceptable for a research-deployment thesis VM; for a production system add a blue/green deploy step.
- **Core-rule audit:** all changes key on payload metadata (`content_kind`, `table_section`, `table_index`, `row_index`) and structural properties (row count). No per-URL, per-query, or per-keyword logic.
