# Sprint 13 — Czech retrieval improvements

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land the three highest-leverage findings from the 2026-05-12 audit (post-devil's-advocate) on a dedicated branch, eval after each change, keep `master` stable.

**Architecture:** Three independent changes, ordered (a) eval-cycle speed (no-reindex first), (b) risk (lowest first), (c) reindex-noise budget (reindex once at the end so the ±0.5–1.5 pp BGE-M3 reindex-noise floor doesn't muddy the A/Bs for the other two).

1. **Reranker swap** (`jina-reranker-v2-base-multilingual` → `BAAI/bge-reranker-v2-m3`) — config + model-load change, no reindex.
2. **Core-rule debt cleanup** — replace `_archive_filter` keyword trigger with a payload/intent-keyed helper; flip `h5_admin_contact_ce` default OFF (ablation row says −5.43 net).
3. **PDF ingest hygiene** — mimetype reject at download (drop the ~28 % renamed `.docx`/`.doc`/`.ppt`/`.zip` zombies) and verify F-S10-b is actually closed in the current code (the propagation block exists; we just need to confirm `_derive_degree_level` catches the failing examples).

**Tech Stack:** Python, Streamlit, Qdrant, BGE-M3 (remote API + local CPU fallback), `sentence_transformers.CrossEncoder`, pdfplumber, simplemma, Ollama (Llama 3.1 / qwen3-14b judge).

**Sources for the 3 picks:**
- 2026-05-12 chunking / PDF / retrieval audits + literature scan (this session).
- Devil's-advocate counter-audit (this session) — invalidated my initial chunking and BM25-symmetry claims and reframed the priority list.
- `CLAUDE.md` § "Known limitations" — names the Jina-v2 CE bias as the binding architectural constraint.
- `backend/docs/EVAL_RESULTS.md` Sprints 4, 5, 10, 12 — confirm the same Synth(H) ~73–76 ceiling across nine months of pre-CE mechanic tuning.

---

## Pre-flight

**Assumptions to confirm before starting** (cheap reads, ~5 min):

- [ ] `git status` clean on master (only the four untracked `tools_diag_*.py` + `threshold_sweep_cache.json` are expected; do not stage them).
- [ ] BGE-M3 remote API is reachable (`backend/config.py` prints `✅ BGE-M3 API dostupné` on import). If not, the local CPU fallback works but reindex and eval will be ~10× slower.
- [ ] Ollama is reachable on `10.5.32.17:11434` (the `qwen3:14b` faithfulness judge + Llama 3.1 generation depend on this).
- [ ] Qdrant `fai_utb_bge` collection is present and serves queries.
- [ ] `nvidia-smi` shows the 4 GB RTX 3050 Ti idle (or close to it) — reranker model swap requires loading a fresh checkpoint and the side-by-side A/B may briefly hold both models in VRAM.

**Exit-on-regression policy:**

- Each task ends with an eval row appended to `backend/docs/EVAL_RESULTS.md`.
- If Para(H) or Synth(H) drops > 1.5 pp vs the previous row on the same branch (i.e. beyond the documented ±0.5–1.5 pp reindex-noise floor), **stop and revert that task's commit** before moving on. Do not chain a second risky change onto an unexplained regression.
- The DA's strongest objection was that "ingest changes guarantee ±2-3 pp Synth noise". Treat any Task 5–7 movement as suspect until repeated.

---

## Task 0: Branch + plan file

**Files:**
- Create: branch `sprint-13-retrieval-improvements`
- Already created by this plan: `backend/docs/plans/2026-05-12-czech-retrieval-improvements.md`

- [ ] **Step 1: Verify master is clean**

```bash
git status
git log -1 --oneline
```
Expected: branch master, last commit `9b65a04 docs(eval): Sprint 12 row + F-S12-a/b follow-ups`. The four untracked `tools_diag_*.py` and `threshold_sweep_cache.json` are fine — they'll travel into the branch with us.

- [ ] **Step 2: Create the branch**

```bash
git checkout -b sprint-13-retrieval-improvements
```

- [ ] **Step 3: Stage and commit the plan file**

```bash
git add backend/docs/plans/2026-05-12-czech-retrieval-improvements.md
git commit -m "docs(plans): Sprint 13 plan for Czech retrieval improvements"
```

---

## Task 1: Reranker A/B prep — make the model name configurable via env

**Files:**
- Modify: `backend/constants.py` (around line 95)
- Verify: `backend/config.py` (around line 234) — already loads `RERANKER_MODEL` via `_resolve_hf_snapshot()`. Confirm no other file hardcodes the Jina path.

**Why this step first:** The CrossEncoder load in `config.py` runs at import time. Making the model name env-overridable means we can A/B without editing source for each run — `RERANKER_MODEL=BAAI/bge-reranker-v2-m3 python -u backend/eval/compare_variants.py --log`.

- [ ] **Step 1: Read current state**

```bash
grep -n "RERANKER_MODEL" backend/constants.py backend/config.py
```
Expected: `constants.py:95: RERANKER_MODEL_NAME = "jinaai/jina-reranker-v2-base-multilingual"` AND/OR an alias `RERANKER_MODEL = ...` that `config.py:234` imports. Note which name is in use (some places use `RERANKER_MODEL`, the legacy alias may already exist).

- [ ] **Step 2: Add env override in `constants.py`**

Find the existing line (around 95):
```python
RERANKER_MODEL_NAME  = "jinaai/jina-reranker-v2-base-multilingual"
```

Replace with:
```python
RERANKER_MODEL_NAME  = os.environ.get(
    "RERANKER_MODEL",
    "jinaai/jina-reranker-v2-base-multilingual",
)
```

If `import os` is not already at the top of `constants.py`, add it.

- [ ] **Step 3: Verify config.py picks it up**

```bash
RERANKER_MODEL=BAAI/bge-reranker-v2-m3 python -c "from backend import config; print(config.RERANKER_MODEL_NAME)"
```
Expected: `BAAI/bge-reranker-v2-m3` printed (the model **must not** be loaded yet — this is just the constant). If the import side-effect tries to load the reranker, that's also fine; it'll show whether the HF snapshot is cached.

- [ ] **Step 4: Commit**

```bash
git add backend/constants.py
git commit -m "feat(retrieval): Sprint 13 — RERANKER_MODEL env override for A/B"
```

---

## Task 2: Reranker swap A/B — `BAAI/bge-reranker-v2-m3`

**Files:**
- No source edits (driven by env var from Task 1).
- Test: `backend/tests/test_retrieval.py` smoke run.
- Eval: `backend/eval/compare_variants.py`.
- Append a row to `backend/docs/EVAL_RESULTS.md`.

**Why BGE-reranker-v2-m3:** same VRAM class, multilingual-trained including Czech, better behaviour on MIRACL-style structured passages per the literature scan. Compatible with the existing `sentence_transformers.CrossEncoder` loader (no API change). Max sequence length is 1024 — matches `RERANKER_MAX_LENGTH`.

- [ ] **Step 1: Pre-warm the HuggingFace snapshot**

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```
Expected: download completes, prints local cache path. ~1.1 GB. Do this **before** the eval run so the download doesn't pollute timing data.

- [ ] **Step 2: Smoke-test retrieval with the new reranker**

```bash
RERANKER_MODEL=BAAI/bge-reranker-v2-m3 python backend/tests/test_retrieval.py --no-log --no-full --test 1
```
Expected: prints retrieval results for the first test query, includes `Reranker: BAAI/bge-reranker-v2-m3 (device: ...)` in the load banner. Watch GPU memory in a second shell via `watch -n 1 nvidia-smi`. Abort if it OOMs or hangs.

- [ ] **Step 3: Run the full A/B comparison vs the live Jina baseline**

Capture the master/Jina-baseline numbers first (only needs `--only para` for the fast cycle; rerun without `--only` if positive):

```bash
python -u backend/eval/compare_variants.py --only para --log 2>&1 | tee test_logs/sprint13_t2_jina_para.log
RERANKER_MODEL=BAAI/bge-reranker-v2-m3 python -u backend/eval/compare_variants.py --only para --log 2>&1 | tee test_logs/sprint13_t2_bge_para.log
```
Expected: each completes in ~10–20 min on the GCP VM depending on Ollama load. Compare Para(H) totals between the two logs.

- [ ] **Step 4: Decide go/no-go**

Read the bottom of each log for the `## Souhrn` block (or the summary tables — exact format documented in `compare_variants.py`):

- If BGE > Jina by ≥ 1.5 pp on Para(H) and not worse by > 1.0 pp on any other metric → **proceed to Task 3** (run the full eval next, then commit the config flip).
- If BGE ≈ Jina (within ±1.0 pp) → **proceed to Task 3 but log it as inconclusive** in EVAL_RESULTS; the next gate is the full synth + ablation pass.
- If BGE < Jina by > 1.5 pp on any metric → **stop, revert Task 1 commit, write a row in EVAL_RESULTS documenting the negative result, skip to Task 4** (the rest of the plan does not depend on the reranker).

- [ ] **Step 5: Run the full eval (paraphrase + synthetic + ablation) on the chosen reranker only**

```bash
RERANKER_MODEL=BAAI/bge-reranker-v2-m3 python -u backend/eval/compare_variants.py --log 2>&1 | tee test_logs/sprint13_t2_bge_full.log
```

- [ ] **Step 6: Flip the default if positive**

If the decision in Step 4 was go, change the literal in `constants.py`:

```python
RERANKER_MODEL_NAME  = os.environ.get(
    "RERANKER_MODEL",
    "BAAI/bge-reranker-v2-m3",
)
```

- [ ] **Step 7: Append an EVAL_RESULTS row**

In `backend/docs/EVAL_RESULTS.md`, append under § "A/B runs":

```
| 2026-05-1X | Sprint 13 T2 — reranker swap Jina v2 → BGE-reranker-v2-m3 | <commit> | Para H xx.x / B xx.x | Synth H xx.x / B xx.x | test_logs/sprint13_t2_bge_full.log | <one-line note on table-anchored canonical recovery, if any> |
```

- [ ] **Step 8: Commit**

```bash
git add backend/constants.py backend/docs/EVAL_RESULTS.md test_logs/sprint13_t2_*.log
git commit -m "feat(retrieval): Sprint 13 — reranker swap Jina v2 → BGE-reranker-v2-m3"
```

---

## Task 3: (Conditional) Raise `RERANK_TOP_N` 20 → 32

**Run only if Task 2 ended positive.** Skip otherwise.

**Why:** With Jina v2, RERANK_TOP_N=40 hung the GPU (per the inline constants.py comment). BGE-reranker-v2-m3 has different memory characteristics; if the swap freed headroom, bumping the pool from 20 → 32 lets the canonical chunk at raw-RRF rank 21 actually reach the CE.

**Files:**
- Modify: `backend/constants.py:98`

- [ ] **Step 1: Probe GPU memory at top_n=32**

```bash
RERANKER_MODEL=BAAI/bge-reranker-v2-m3 RERANK_TOP_N=32 python backend/tests/test_retrieval.py --no-log --no-full --test 1
```
Watch `nvidia-smi` in a second shell. Expected: peak VRAM stays under ~3.6 GB (leaving headroom for the dense model resident in the same process). If it OOMs or hangs, **stop** — skip the rest of Task 3.

- [ ] **Step 2: Add env override**

In `backend/constants.py`:
```python
RERANK_TOP_N         = int(os.environ.get("RERANK_TOP_N", "20"))
```

- [ ] **Step 3: A/B at 32 vs 20**

```bash
RERANKER_MODEL=BAAI/bge-reranker-v2-m3 RERANK_TOP_N=20 python -u backend/eval/compare_variants.py --only para --log 2>&1 | tee test_logs/sprint13_t3_top20.log
RERANKER_MODEL=BAAI/bge-reranker-v2-m3 RERANK_TOP_N=32 python -u backend/eval/compare_variants.py --only para --log 2>&1 | tee test_logs/sprint13_t3_top32.log
```

- [ ] **Step 4: Flip default if 32 wins ≥ 1.0 pp Para(H)**

```python
RERANK_TOP_N         = int(os.environ.get("RERANK_TOP_N", "32"))
```

- [ ] **Step 5: EVAL_RESULTS row + commit**

```bash
git add backend/constants.py backend/docs/EVAL_RESULTS.md test_logs/sprint13_t3_*.log
git commit -m "feat(retrieval): Sprint 13 — bump RERANK_TOP_N 20 → 32 on bge-reranker-v2-m3"
```

---

## Task 4: Replace `_archive_filter` keyword trigger with an intent helper

**Files:**
- Modify: `backend/intent.py` (add `_query_asks_archive` near `_query_asks_admin_contact` around line 635)
- Modify: `backend/search.py` (around line 122 — the `_wants_archive` substring assignment)
- Test: `backend/tests/test_retrieval.py` smoke

**Why:** `search.py:122` keys on `'archiv' in _query_norm or 'seznam' in _query_norm` — a documented Core-rule violation (keyword-keyed trigger). The target (`is_archive=True`) is payload-keyed, which is fine; only the trigger needs to move to an intent helper.

- [ ] **Step 1: Write a smoke test for the new helper**

Append to `backend/tests/test_retrieval.py` (or, if there's no intent-helper test file yet, create `backend/tests/test_intent_helpers.py`):

```python
def test_query_asks_archive_positive():
    from backend.intent import _query_asks_archive
    assert _query_asks_archive("kde najdu archiv aktualit")
    assert _query_asks_archive("seznam ředitelských rozhodnutí")
    assert _query_asks_archive("starsi rozhodnuti dekana")  # no diacritics, no 'archiv'/'seznam' string

def test_query_asks_archive_negative():
    from backend.intent import _query_asks_archive
    assert not _query_asks_archive("kdy ma otevreno studijni oddeleni")
    assert not _query_asks_archive("podminky prijeti na bakalarske studium")
    assert not _query_asks_archive("kolik stoji studium")
```

- [ ] **Step 2: Run the test, watch it fail**

```bash
python -m pytest backend/tests/test_intent_helpers.py -v
```
Expected: `ImportError: cannot import name '_query_asks_archive' from 'backend.intent'`

- [ ] **Step 3: Implement `_query_asks_archive`**

In `backend/intent.py`, near `_query_asks_admin_contact` (around line 635), following the same anchor-embedding pattern used by `_query_asks_office_hours` and `_query_asks_contact`:

```python
_ARCHIVE_ANCHORS = (
    "archiv aktualit",
    "seznam rozhodnutí děkana",
    "starší rozhodnutí",
    "archiv dokumentů",
    "historický seznam",
)
_ARCHIVE_THRESHOLD = 0.55  # mirror _CONTACT_THRESHOLD; tune by eval if needed

_archive_vecs = None

def _query_asks_archive(query: str) -> bool:
    """Gate signal for surfacing is_archive=True chunks.

    True when the query plausibly intends to browse a historical / archive
    listing (rather than the current canonical page). Composed from intent
    anchors + a diacritic-stripped fallback for the two highest-frequency
    surface forms. Payload-keyed target (is_archive=True) is unaffected.
    """
    global _archive_vecs
    if _archive_vecs is None:
        anchors = list(_ARCHIVE_ANCHORS) + [strip_diacritics(a) for a in _ARCHIVE_ANCHORS]
        _archive_vecs = embedding_model.encode(anchors)
    if float((_archive_vecs @ _get_intent_vec(query)).max()) > _ARCHIVE_THRESHOLD:
        return True
    return _query_has_any(query, ('archiv', 'seznam', 'starsi', 'historick'))
```

- [ ] **Step 4: Run the test, watch it pass**

```bash
python -m pytest backend/tests/test_intent_helpers.py -v
```
Expected: 2 passed.

- [ ] **Step 5: Wire it into `search.py`**

Find at `backend/search.py:121-128`:
```python
_query_norm = _normalize_match_text(query)
_wants_archive = 'archiv' in _query_norm or 'seznam' in _query_norm
_archive_filter = None if _wants_archive else qdrant_models.Filter(
    must_not=[qdrant_models.FieldCondition(
        key="is_archive",
        match=qdrant_models.MatchValue(value=True),
    )]
)
```

Replace with:
```python
from backend.intent import _query_asks_archive  # add near other intent imports at top of file
...
_wants_archive = _query_asks_archive(query)
_archive_filter = None if _wants_archive else qdrant_models.Filter(
    must_not=[qdrant_models.FieldCondition(
        key="is_archive",
        match=qdrant_models.MatchValue(value=True),
    )]
)
```
The `_query_norm` line stays — it has other callers further down the function (verify with `grep -n _query_norm backend/search.py`).

- [ ] **Step 6: Smoke test through the live pipeline**

```bash
python backend/tests/test_retrieval.py --no-log --test 1
```
Expected: no exceptions, no behaviour change on the smoke query (which doesn't mention archive).

- [ ] **Step 7: Eval**

```bash
python -u backend/eval/compare_variants.py --only para --log 2>&1 | tee test_logs/sprint13_t4_archive_intent.log
```
Expected: within ±0.5 pp of the Task 2/3 baseline on Para(H). The change is a near-no-op on the standard eval set; we're paying down debt, not chasing recall.

- [ ] **Step 8: EVAL_RESULTS row + commit**

```bash
git add backend/intent.py backend/search.py backend/tests/test_intent_helpers.py backend/docs/EVAL_RESULTS.md test_logs/sprint13_t4_*.log
git commit -m "refactor(retrieval): Sprint 13 — replace _archive_filter keyword trigger with intent helper"
```

---

## Task 5: Default `h5_admin_contact_ce` OFF

**Files:**
- Modify: `backend/search.py` (around line 619)
- Modify: `backend/docs/EVAL_RESULTS.md`

**Why:** Rank-sweep 2026-04-10 logged this toggle as **−5.43 net** (most harmful single toggle measured), but it stayed on by default to preserve a few admin-contact recall cases. With the reranker swap landing on table-anchored canonicals (Task 2), the admin-contact failure mode this toggle was meant to backstop should be largely covered by CE alone.

- [ ] **Step 1: Flip the gate**

At `backend/search.py:619`, the current line is:
```python
if "h5_admin_contact_ce" not in disabled and ce_scores and _RERANKER_AVAILABLE:
```

The cleanest flip is to make the toggle **opt-in** rather than opt-out — invert the semantics. Add a constant in `backend/constants.py`:

```python
H5_ADMIN_CONTACT_CE_DEFAULT_ENABLED = False   # rank-sweep 2026-04-10 logged -5.43 net
```

Then at `search.py:619`:
```python
from backend.constants import H5_ADMIN_CONTACT_CE_DEFAULT_ENABLED
...
_h5_enabled = (
    "h5_admin_contact_ce" not in disabled
    if H5_ADMIN_CONTACT_CE_DEFAULT_ENABLED
    else "h5_admin_contact_ce_force_on" in disabled  # repurpose disabled set as opt-in flag
)
if _h5_enabled and ce_scores and _RERANKER_AVAILABLE:
```

Alternative (simpler, less flexible): just early-return the block:
```python
if False and "h5_admin_contact_ce" not in disabled and ce_scores and _RERANKER_AVAILABLE:
```
Don't ship the `if False` version — it's dead-code debt. Use the opt-in flag pattern.

- [ ] **Step 2: Eval**

```bash
python -u backend/eval/compare_variants.py --log 2>&1 | tee test_logs/sprint13_t5_h5_off.log
```
Expected: Para(H) and Synth(H) climb by 0.5–2 pp vs Task 4 (the rank-sweep predicts ~5 pp net but that was on master's old reranker; with BGE-reranker-v2-m3 the gain may be smaller because the new reranker has less narrative bias to begin with).

- [ ] **Step 3: EVAL_RESULTS row + commit**

```bash
git add backend/search.py backend/constants.py backend/docs/EVAL_RESULTS.md test_logs/sprint13_t5_*.log
git commit -m "feat(retrieval): Sprint 13 — flip h5_admin_contact_ce default OFF (rank-sweep -5.43)"
```

---

## Task 6: PDF mimetype reject at download

**Files:**
- Modify: `backend/ingest/pdf_download.py` (the `_download_one` helper, around line 90+ — read the whole file once before editing; `Read` it without offset to get the full function)
- Test: `backend/tests/test_pdf_download.py` (new)

**Why:** `file backend/data/downloaded_pdfs/*.pdf | grep -cv "PDF document"` → 1100/3983 (27.6 %). These are renamed `.docx`/`.doc`/`.ppt`/`.zip`/HTML stubs that `pdfplumber.open()` silently fails on, producing zero chunks. Filename-based skip-on-exists at `pdf_download.py:71-79` means they squat forever. Rejecting at download (and writing them to a quarantine list) means: (a) future re-runs don't waste bandwidth; (b) the quarantine list becomes a worklist for a future "convert non-PDFs via `docx2txt` / LibreOffice" follow-up.

- [ ] **Step 1: Read the current `_download_one`**

```bash
grep -n "_download_one" backend/ingest/pdf_download.py
```
Note the exact line range — the function probably lives below `_load_urls` and above the orchestration at line 60+.

- [ ] **Step 2: Write a failing test**

Create `backend/tests/test_pdf_download.py`:

```python
import io
import pathlib
from unittest.mock import patch, MagicMock

from backend.ingest.pdf_download import _download_one  # adjust if the helper is named differently


def _fake_response(payload: bytes, status: int = 200):
    resp = MagicMock()
    resp.status_code = status
    resp.headers = {"Content-Type": "application/octet-stream"}
    resp.iter_content = lambda chunk_size: [payload]
    resp.raise_for_status = lambda: None
    return resp


def test_download_one_accepts_real_pdf(tmp_path: pathlib.Path):
    dest = tmp_path / "ok.pdf"
    with patch("backend.ingest.pdf_download.requests.get",
               return_value=_fake_response(b"%PDF-1.4\n%...")) as m:
        ok = _download_one("https://example/x.pdf", dest, timeout=10)
    assert ok is True
    assert dest.exists()
    assert dest.read_bytes().startswith(b"%PDF-")


def test_download_one_rejects_docx_masquerading_as_pdf(tmp_path: pathlib.Path):
    dest = tmp_path / "zombie.pdf"
    # ZIP magic = first 4 bytes 'PK\x03\x04' (docx/zip/pptx all share this)
    with patch("backend.ingest.pdf_download.requests.get",
               return_value=_fake_response(b"PK\x03\x04...docxbody...")) as m:
        ok = _download_one("https://example/zombie.pdf", dest, timeout=10)
    assert ok is False, "Should reject non-PDF magic bytes"
    assert not dest.exists(), "Should not write the file to disk"
```

- [ ] **Step 3: Run the test, watch it fail**

```bash
python -m pytest backend/tests/test_pdf_download.py -v
```
Expected: both tests fail. The first because the current implementation may not use `requests.get` exactly that way (read the source and adjust the patch target). The second because there's no magic-byte check yet.

- [ ] **Step 4: Implement the magic-byte check in `_download_one`**

In `backend/ingest/pdf_download.py`, inside `_download_one` (read the function first, then add this check right after the response body is buffered, **before** writing to disk):

```python
# Reject non-PDF mimetypes (renamed .docx/.doc/.ppt/.zip from WordPress mdocs).
# Filename-based skip-on-exists upstream means zombie files persist across
# reindexes, so reject at download time and write the rejected URL to a
# quarantine log for follow-up.
if not payload.startswith(b"%PDF-"):
    quarantine = dest.parent / "_quarantine.txt"
    with quarantine.open("a", encoding="utf-8") as fh:
        fh.write(f"{url}\t{len(payload)} bytes\tmagic={payload[:8]!r}\n")
    return False
```

Where `payload` is the buffered response body. If `_download_one` currently streams to disk in chunks, refactor it to first buffer into memory (these PDFs are typically < 50 MB) or read the first 8 bytes from the iterator before deciding.

- [ ] **Step 5: Run the test, watch it pass**

```bash
python -m pytest backend/tests/test_pdf_download.py -v
```
Expected: 2 passed.

- [ ] **Step 6: Audit the existing corpus**

This is one-off cleanup, not part of the commit:

```bash
ls backend/data/downloaded_pdfs/*.pdf | \
  xargs -I{} bash -c 'magic=$(head -c 5 "{}"); if [ "$magic" != "%PDF-" ]; then echo "{}"; fi' \
  > /tmp/sprint13_non_pdf.txt
wc -l /tmp/sprint13_non_pdf.txt
```
Expected: ~1100 lines (matches DA audit). These files can stay on disk (they don't harm anything — `pdfplumber.open` returns nothing and the page-doc loop short-circuits at the empty list). But you can **delete them** to claw back disk + simplify future audits:

```bash
xargs -a /tmp/sprint13_non_pdf.txt rm -v
```
Or leave them and rely on the magic-byte check to prevent re-downloads.

- [ ] **Step 7: Commit**

```bash
git add backend/ingest/pdf_download.py backend/tests/test_pdf_download.py
git commit -m "fix(ingest): Sprint 13 — reject non-PDF mimetypes at download (mdocs zombies)"
```

---

## Task 7: Verify F-S10-b is actually closed

**Files:**
- Read-only audit of `backend/ingest/pdf_extraction.py:519-528` (the existing `degree_level` propagation block) + the two failing examples from EVAL_RESULTS Sprint 10.

**Why this is verification, not a fix:** the audit / DA both flagged F-S10-b as the "smallest unfixed structural mistake". But the propagation block already exists in code (I read it during plan-drafting). Either (a) it was added between when the F-S10-b row was logged and now — in which case Sprint 12 should have re-tested and there should be a closing row, or (b) it was added but doesn't catch the two failing files because `_derive_degree_level` doesn't fire on their page-1 text.

- [ ] **Step 1: Pull the F-S10-b examples from EVAL_RESULTS**

```bash
grep -n "F-S10-b\|32292\|33270" backend/docs/EVAL_RESULTS.md
```
Note the queries (Q1, Q4 — the SWI-Mgr-vs-Bc-directive failure) and the canonical `mdocs-file=` values.

- [ ] **Step 2: Re-run the failing queries through `diagnose_query.py`**

```bash
python backend/tools/diagnose_query.py "podminky prijeti SWI Mgr"
python backend/tools/diagnose_query.py "prijimaci rizeni SWI navazujici"
```
Inspect the top-12 output. For each `mdocs-file=32292` and `33270` chunk that appears, look at its `degree_level` field in the payload. If `degree_level` is `'bakalářské'` (correctly propagated) but the Mgr query still surfaces it → the demote isn't strong enough; that's a separate problem from F-S10-b. If `degree_level` is `''` or `None` → propagation is broken; verify `_derive_degree_level` against the actual page-1 text of those PDFs.

- [ ] **Step 3a (if propagation is broken): patch `_derive_degree_level`**

Read `_derive_degree_level` (it's somewhere in `pdf_extraction.py` — `grep -n _derive_degree_level backend/ingest/pdf_extraction.py`). Common failure mode: page-1 of a directive uses "rozhodnutí děkana o podmínkách přijímacího řízení pro **bakalářské** studijní programy" — the word "bakalářské" is present but `_derive_degree_level` may only check the URL or the title, not the body. Extend it to also scan `body_text` if `url` and `title` are both ambiguous:

```python
def _derive_degree_level(url: str, title: str, body_text: str) -> str:
    # existing url + title checks ...

    # Fallback: scan the body for an unambiguous degree token. Cover pages
    # of admission directives reliably carry exactly one of these phrases.
    body_lower = body_text.lower()
    if 'bakalářské studijní program' in body_lower or 'bakalarske studijni program' in body_lower:
        return 'bakalářské'
    if 'magisterské studijní program' in body_lower or 'magisterske studijni program' in body_lower:
        return 'magisterské'
    if 'doktorské studijní program' in body_lower or 'doktorske studijni program' in body_lower:
        return 'doktorské'
    return ''
```

- [ ] **Step 3b (if propagation is fine, demote is weak): note in EVAL_RESULTS and skip**

Just append a row to EVAL_RESULTS:
```
| 2026-05-1X | Sprint 13 T7 — F-S10-b verification | <commit> | n/a (verification only) | n/a | n/a | F-S10-b propagation correct; remaining failure is degree-demote strength on Mgr-vs-Bc, not a missing field. Pulled into future Sprint. |
```
Do not chase the demote-strength issue this Sprint — it needs its own scoping.

- [ ] **Step 4: Commit (only if Step 3a ran)**

```bash
git add backend/ingest/pdf_extraction.py
git commit -m "fix(ingest): Sprint 13 — extend _derive_degree_level body fallback for F-S10-b"
```

---

## Task 8: Reindex (only if Task 6 or 7 actually changed ingest output)

**Files:**
- `backend/constants.py` (bump `PDF_CACHE_VERSION`)
- `backend/ingest/update_pipeline.py` is invoked, not edited.

**Why:** Task 6 only changes *future* downloads; the existing corpus already has the zombies on disk so no reindex is forced. Task 7 may or may not have changed ingest output. **Skip this task entirely if neither Task 6 deleted zombies on disk nor Task 7 ran Step 3a.**

- [ ] **Step 1: Decide whether reindex is needed**

```
Did Task 6 Step 6 delete the zombie files? → YES → reindex
Did Task 7 Step 3a patch `_derive_degree_level`? → YES → reindex (bump PDF_CACHE_VERSION first)
Neither? → SKIP this task.
```

- [ ] **Step 2: Bump cache version (Task 7 case only)**

In `backend/ingest/pdf_extraction.py` (the constant is near the top, search for `PDF_CACHE_VERSION`):

```python
PDF_CACHE_VERSION = 4  # was 3; bumped for Sprint 13 T7 _derive_degree_level body fallback
```

- [ ] **Step 3: Run the full pipeline**

```bash
python -u backend/ingest/update_pipeline.py 2>&1 | tee test_logs/sprint13_t8_reindex.log
```
Expected: PDF cache invalidated and re-extracted (Task 7), scrape runs, BGE-M3 encodes, Qdrant upsert completes. Typical wall time ~30–90 min depending on BGE-M3 API throughput.

- [ ] **Step 4: Smoke-test post-reindex**

```bash
python backend/tests/test_retrieval.py --no-log --no-full
```
Expected: all tests pass on the first try. If anything regresses, **stop** — the reindex shuffled BGE-M3 embedding space by more than the documented ±1.5 pp floor.

- [ ] **Step 5: Commit cache-version bump (if applicable)**

```bash
git add backend/ingest/pdf_extraction.py
git commit -m "chore(ingest): Sprint 13 — bump PDF_CACHE_VERSION for T7 fallback"
```

---

## Task 9: Final eval + PR (don't merge)

**Files:**
- `backend/docs/EVAL_RESULTS.md` (final Sprint 13 row, consolidating the per-task rows into a "Sprint 13 net" entry)
- `gh pr create` (open as draft against master; do not auto-merge)

- [ ] **Step 1: Full eval on the final branch state**

```bash
python -u backend/eval/compare_variants.py --log 2>&1 | tee test_logs/sprint13_final.log
python -u backend/eval/compare_models.py 2>&1 | tee test_logs/sprint13_final_faith.log
```

- [ ] **Step 2: Append the Sprint 13 net row**

```
| 2026-05-1X | Sprint 13 net — reranker (BGE-v2-m3) + RERANK_TOP_N=32 + archive intent + h5 OFF + mimetype reject (+ T7 fallback if applied) | <branch HEAD commit> | Para H xx.x / B xx.x | Synth H xx.x / B xx.x | test_logs/sprint13_final.log | <one-line summary; flag any per-task surprise> |
```

- [ ] **Step 3: Open a draft PR**

```bash
git push -u origin sprint-13-retrieval-improvements
gh pr create --draft --title "Sprint 13 — Czech retrieval improvements" --body "$(cat <<'EOF'
## Summary
- Reranker swap: `jina-reranker-v2-base-multilingual` → `BAAI/bge-reranker-v2-m3` (+ optional `RERANK_TOP_N` 20 → 32).
- Core-rule debt: `_archive_filter` keyword trigger → `_query_asks_archive` intent helper; flip `h5_admin_contact_ce` default OFF (rank-sweep 2026-04-10 was −5.43 net).
- Ingest hygiene: mimetype reject at PDF download to drop the ~28 % renamed `.docx`/`.doc`/`.ppt`/`.zip` zombies; F-S10-b verification (+ targeted `_derive_degree_level` body fallback if needed).

Driven by the 2026-05-12 audit + devil's-advocate counter-audit (see `backend/docs/plans/2026-05-12-czech-retrieval-improvements.md`).

## Test plan
- [ ] Smoke: `python backend/tests/test_retrieval.py --no-log`
- [ ] A/B per task (logs in `test_logs/sprint13_t*.log`)
- [ ] Final full eval: `test_logs/sprint13_final.log`
- [ ] Faithfulness: `test_logs/sprint13_final_faith.log`

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

- [ ] **Step 4: Stop. Do NOT merge.**

Per the requirement to keep master stable, hand off to the user for review. The branch lives, EVAL_RESULTS has the data, the PR is a draft.

---

## Risks I am NOT addressing in this Sprint, and why

- **Full Docling / MinerU PDF migration.** Closest analog (2026-04-13 contextual-retrieval pilot `dc1638c`) lost at full corpus (Para 86.4 → 83.6, Synth 75.6 → 73.6). Re-extracting 2883 PDFs guarantees a ±2-3 pp Synth reindex-noise event; the 1100 mimetype-zombies are admin cruft, not student-facing docs. Wrong cost/benefit for a Sprint.
- **Anthropic Contextual Retrieval (LLM-written ~80-token chunk headers).** Same `dc1638c` pilot regressed both metrics. Don't re-litigate without a stronger reason than "literature says it helps".
- **Token-based chunk budgeting.** Plausible but unmeasured in the audit. Park for now; reranker swap is the higher-leverage bet on the same eval cycle.
- **Lemmatizer upgrade `simplemma → MorphoDiTa`.** Czech-specific and untested. Worth a single A/B run, but it carries an index-side recompute (re-lemmatize the corpus) that compounds with any reindex. Defer to Sprint 14 unless Task 2 fails to move the needle.
- **Chunk linearization for tables.** Sprint 5 explicit known-TODO. Higher implementation cost; should be its own plan, not a Task 10 here.

---

## Self-review (per writing-plans skill)

- **Spec coverage.** The user asked: (a) "3 issues are worthy of changing" — covered in the preamble; all three appear as Tasks 2/4–5/6–7. (b) "break it into separate steps and plan how to make them all" — done, 9 tasks × 3–8 steps each. (c) "separate branch" — Task 0 creates `sprint-13-retrieval-improvements`. ✅
- **Placeholder scan.** No "TBD" / "TODO" / "implement later". Two intentional `<commit>` / `2026-05-1X` placeholders in EVAL_RESULTS row templates (those are filled at execute time and that's the right shape — the row format is documented in CLAUDE.md). ✅
- **Type / name consistency.** `RERANKER_MODEL_NAME` is the constant in `constants.py:95`; `config.py:234` imports `RERANKER_MODEL` (legacy alias). Task 1 Step 1 asks the executor to grep and confirm before editing. Other names cross-referenced from current code: `_RERANKER_AVAILABLE`, `RERANK_TOP_N`, `ADMIN_RERANK_CAP`, `_query_asks_admin_contact`, `_query_asks_office_hours`, `_query_asks_contact`, `_CONTACT_ANCHORS`, `_CONTACT_THRESHOLD`, `strip_diacritics`, `_get_intent_vec`, `embedding_model`, `_query_has_any`, `_normalize_match_text`, `is_archive`, `_derive_degree_level`, `PDF_CACHE_VERSION`. All taken directly from reads during plan-drafting. ✅
- **Reindex-noise budget.** Tasks 2–5 share one reranker config; Task 6 doesn't touch ingest output (only downloads); Task 7 may reindex but is gated. Task 8 is the only deliberate reindex point. Eval rows are appended after each non-reindex task so we can pin down where any movement came from. ✅
