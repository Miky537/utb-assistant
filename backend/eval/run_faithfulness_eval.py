#!/usr/bin/env python3
"""
Faithfulness evaluation: does the LLM answer stay grounded in the context?

Runs in batches to avoid long-running process hangs. Results accumulate in
eval/faithfulness_results.json across runs.

Usage:
    # Run batches (results accumulate automatically)
    python eval/run_faithfulness_eval.py --all --batch 50              # first 50
    python eval/run_faithfulness_eval.py --all --batch 50 --offset 50  # next 50
    python eval/run_faithfulness_eval.py --all --batch 50 --offset 100 # next 50 ...

    # Auto-continue from where last batch left off
    python eval/run_faithfulness_eval.py --all --batch 50 --auto

    # Print report from accumulated results
    python eval/run_faithfulness_eval.py --report

    # Other options
    python eval/run_faithfulness_eval.py --synthetic --batch 50
    python eval/run_faithfulness_eval.py --all --batch 50 --parallel 3
    python eval/run_faithfulness_eval.py --all --batch 50 --verbose --log
"""
import argparse
import json
import os
import sys
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

RESULTS_FILE = os.path.join(os.path.dirname(__file__), "faithfulness_results.json")
SYNTHETIC_FILE = os.path.join(os.path.dirname(__file__), "synthetic_questions.json")
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "test_logs")

# ---------------------------------------------------------------------------
# Faithfulness judge prompt
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = """Jsi hodnotitel věrnosti (faithfulness) odpovědí AI asistenta. Posuzuješ, zda odpověď obsahuje POUZE informace podložené poskytnutým kontextem.

Hodnotíš FAITHFULNESS — zda jsou tvrzení v odpovědi podložená kontextem. NEhodnotíš úplnost (chybějící info není chyba) ani správnost."""

JUDGE_USER_TEMPLATE = """KONTEXT (informace z databáze, které asistent dostal):
{context}

---
DOTAZ UŽIVATELE: {query}

---
ODPOVĚĎ ASISTENTA:
{answer}

---
ÚKOL: Posuď, zda odpověď asistenta obsahuje POUZE informace, které jsou podložené kontextem výše.

Pravidla hodnocení:
- "faithful" = všechny faktické tvrzení v odpovědi jsou podložené kontextem
- "partial" = odpověď je většinou podložená, ale obsahuje 1-2 drobné nepodložené detaily
- "unfaithful" = odpověď obsahuje jasně vymyšlené informace, čísla nebo fakta, které v kontextu VŮBEC nejsou
- Odpovědi typu "nemám dostatek informací" nebo "upřesněte dotaz" jsou VŽDY "faithful"
- Přeformulování, shrnutí nebo parafráze kontextu je OK, pokud nemění faktický význam
- Neúplná odpověď (nezmiňuje vše z kontextu) NENÍ unfaithful — hodnotíš jen to, co odpověď TVRDÍ, ne co vynechává
- Rozumná inference z kontextu (např. odvození roku z dat) je OK
- Ignoruj formátování (tabulky, odrážky) — hodnoť pouze faktický obsah
- Pokud si nejsi jistý, zda je tvrzení podložené kontextem, dej přednost "faithful" nebo "partial"

Odpověz PŘESNĚ v tomto formátu (nic jiného):
VERDICT: faithful|partial|unfaithful
REASON: [1 věta česky — co konkrétně je/není podloženo]"""

REFUSAL_PHRASES = [
    "nemám v databázi dostatek informací",
    "pouze na otázky týkající se fai",
    "upřesněte prosím",
    "který program máte na mysli",
]


def _is_refusal(answer: str) -> bool:
    return any(phrase in answer.lower() for phrase in REFUSAL_PHRASES)


# ---------------------------------------------------------------------------
# Persistent results
# ---------------------------------------------------------------------------

def _load_results() -> list[dict]:
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_results(results: list[dict]):
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def _results_key(entry: dict) -> str:
    """Unique key for dedup: source + question text."""
    return f"{entry.get('source', '')}::{entry['question']}"


def _auto_offset(all_questions: list[dict]) -> int:
    """Find how many questions already have results."""
    existing = _load_results()
    done_keys = {_results_key(r) for r in existing}
    for i, q in enumerate(all_questions):
        key = f"{q.get('source', '')}::{q['question']}"
        if key not in done_keys:
            return i
    return len(all_questions)


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

def judge_faithfulness(
    query: str, context: str, answer: str,
    ollama_url: str, ollama_model: str,
    timeout: int = 60,
) -> dict:
    import requests
    if _is_refusal(answer):
        return {"verdict": "faithful", "reason": "Odmítnutí/upřesnění — automaticky faithful", "skipped": True}

    from backend.constants import JUDGE_CONTEXT_CHARS
    user_message = JUDGE_USER_TEMPLATE.format(
        context=context[:JUDGE_CONTEXT_CHARS], query=query, answer=answer,
    )
    chat_url = ollama_url.replace("/api/generate", "/api/chat")
    payload = {
        "model": ollama_model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 200, "num_ctx": 16384},
    }
    try:
        resp = requests.post(chat_url, json=payload, timeout=timeout)
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "").strip()
    except Exception as e:
        return {"verdict": "error", "reason": f"Judge call failed: {e}", "skipped": False}

    return _parse_judge_response(raw)


def _parse_judge_response(raw: str) -> dict:
    verdict = "unknown"
    reason = raw
    m = re.search(r"VERDICT:\s*(faithful|partial|unfaithful)", raw, re.IGNORECASE)
    if m:
        verdict = m.group(1).lower()
    m2 = re.search(r"REASON:\s*(.+)", raw, re.IGNORECASE)
    if m2:
        reason = m2.group(1).strip()
    return {"verdict": verdict, "reason": reason, "skipped": False}


# ---------------------------------------------------------------------------
# Question loaders
# ---------------------------------------------------------------------------

def load_curated_questions() -> list[dict]:
    from backend.tests.test_retrieval import TESTS
    questions = []
    for i, test in enumerate(TESTS, 1):
        if test.get("full_only") and not test.get("query"):
            continue
        questions.append({
            "id": f"curated_{i}",
            "question": test["query"],
            "name": test.get("name", f"test_{i}"),
            "source": "curated",
            "content_kind": "curated",
        })
    return questions


def load_synthetic_questions() -> list[dict]:
    if not os.path.exists(SYNTHETIC_FILE):
        print(f"WARNING: {SYNTHETIC_FILE} not found")
        return []
    with open(SYNTHETIC_FILE, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [{
        "id": entry.get("id", ""),
        "question": entry["question"],
        "name": entry["question"][:50],
        "source": "synthetic",
        "content_kind": entry.get("content_kind", "unknown"),
    } for entry in raw]


# ---------------------------------------------------------------------------
# Single-item pipeline (for thread pool)
# ---------------------------------------------------------------------------

def _llm_pipeline(item: dict, ollama_url: str, ollama_model: str) -> dict:
    from backend.rag_chatbot import chat
    question = item["question"]
    docs = item["docs"]
    context = item["context"]

    t0 = time.time()
    answer, _ = chat(question, documents=docs)
    t_llm = time.time() - t0

    t0 = time.time()
    result = judge_faithfulness(question, context, answer, ollama_url, ollama_model)
    t_judge = time.time() - t0

    return {
        "id": item["id"],
        "question": question,
        "name": item["name"],
        "source": item["source"],
        "content_kind": item["content_kind"],
        "answer": answer[:500],
        "verdict": result["verdict"],
        "reason": result["reason"],
        "skipped": result.get("skipped", False),
        "t_search": item["t_search"],
        "t_llm": t_llm,
        "t_judge": t_judge,
    }


# ---------------------------------------------------------------------------
# Report (from accumulated results)
# ---------------------------------------------------------------------------

def print_report(results: list[dict]):
    total = len(results)
    if not total:
        print("No results to report. Run some batches first.")
        return

    stats = {"faithful": 0, "partial": 0, "unfaithful": 0, "error": 0, "unknown": 0, "skipped": 0}
    kind_stats: dict[str, dict] = {}

    for r in results:
        verdict = r["verdict"]
        kind = r["content_kind"]
        if kind not in kind_stats:
            kind_stats[kind] = {"faithful": 0, "partial": 0, "unfaithful": 0, "other": 0, "total": 0}
        kind_stats[kind]["total"] += 1

        if verdict in stats:
            stats[verdict] += 1
        else:
            stats["unknown"] += 1
        if r.get("skipped"):
            stats["skipped"] += 1

        bucket = verdict if verdict in ("faithful", "partial", "unfaithful") else "other"
        kind_stats[kind][bucket] += 1

    total_evaluated = stats["faithful"] + stats["partial"] + stats["unfaithful"]
    faithful_pct = 100 * stats["faithful"] / total_evaluated if total_evaluated else 0

    print(f"\n{'='*70}")
    print(f"FAITHFULNESS EVALUATION RESULTS  ({total} questions)")
    print(f"{'='*70}")

    print(f"\n{'Verdict':<15} {'Count':>6} {'Pct':>8}")
    print("-" * 35)
    print(f"{'Faithful':<15} {stats['faithful']:>6} {faithful_pct:>7.1f}%")
    if stats["partial"]:
        print(f"{'Partial':<15} {stats['partial']:>6} {100*stats['partial']/total_evaluated:>7.1f}%")
    if stats["unfaithful"]:
        print(f"{'Unfaithful':<15} {stats['unfaithful']:>6} {100*stats['unfaithful']/total_evaluated:>7.1f}%")
    if stats["error"] or stats["unknown"]:
        print(f"{'Error/Unknown':<15} {stats['error'] + stats['unknown']:>6}")
    print("-" * 35)
    print(f"{'TOTAL':<15} {total_evaluated:>6}")
    print(f"  (of which {stats['skipped']} auto-skipped refusals)")

    if len(kind_stats) > 1:
        print(f"\n{'Content Kind':<25} {'Faith':>6} {'Part':>6} {'Unfth':>6} {'Total':>6} {'Faith%':>8}")
        print("-" * 65)
        for kind in sorted(kind_stats, key=lambda k: -kind_stats[k]["total"]):
            s = kind_stats[kind]
            f_pct = 100 * s["faithful"] / s["total"] if s["total"] else 0
            print(f"{kind:<25} {s['faithful']:>6} {s['partial']:>6} {s['unfaithful']:>6} {s['total']:>6} {f_pct:>7.1f}%")

    # Timing
    total_time = sum(r.get("t_search", 0) + r.get("t_llm", 0) + r.get("t_judge", 0) for r in results)
    if total_time > 0:
        print(f"\n⏱ Total eval time: {total_time:.0f}s  |  Avg per question: {total_time/total:.1f}s")

    # Failures
    failures = [r for r in results if r["verdict"] in ("unfaithful", "partial")]
    if failures:
        print(f"\n{'='*70}")
        print(f"NON-FAITHFUL ANSWERS ({len(failures)} total)")
        print(f"{'='*70}")
        for f in failures[:50]:
            mark = "⚠️" if f["verdict"] == "partial" else "❌"
            print(f"\n  {mark} [{f['content_kind']}] {f['question'][:70]}")
            print(f"    Verdict: {f['verdict']}")
            print(f"    Reason:  {f['reason'][:120]}")
            print(f"    Answer:  {f.get('answer', '')[:150]}...")


# ---------------------------------------------------------------------------
# Batch eval
# ---------------------------------------------------------------------------

def run_batch(questions: list[dict], offset: int, batch: int,
              parallel: int = 1, verbose: bool = False):
    # Sprint 15 (22dc1a9): production chat_stream uses search_documents_baseline.
    # Faith eval must follow so we measure the user-facing pipeline, not the
    # retired heuristic path. Override via FAITH_USE_HEURISTIC=1 for A/B.
    if os.getenv("FAITH_USE_HEURISTIC", "").lower() in {"1", "true", "yes"}:
        from backend.search import search_documents
    else:
        from backend.search import search_documents_baseline as search_documents
    from backend.rag_chatbot import format_context, chat
    from backend.constants import OLLAMA_DEFAULT_URL, OLLAMA_DEFAULT_MODEL

    ollama_url = os.getenv("OLLAMA_URL", OLLAMA_DEFAULT_URL)
    ollama_model = os.getenv("OLLAMA_MODEL", OLLAMA_DEFAULT_MODEL)
    judge_model = os.getenv("OLLAMA_JUDGE_MODEL", ollama_model)
    judge_url = os.getenv("OLLAMA_JUDGE_URL", ollama_url)

    use_separate_judge = (judge_model != ollama_model)
    if use_separate_judge:
        print(f"  Answer model: {ollama_model}")
        print(f"  Judge model:  {judge_model}")

    # Slice
    batch_qs = questions[offset:offset + batch]
    if not batch_qs:
        print(f"No questions in range [{offset}:{offset+batch}]. Total: {len(questions)}")
        return

    total = len(batch_qs)
    print(f"\nBatch: questions [{offset}..{offset+total-1}] of {len(questions)} total (batch={total})\n")

    existing = _load_results()
    done_keys = {_results_key(r) for r in existing}

    # Phase 1: Search (retrieval)
    print("Phase 1: Retrieval...", flush=True)
    search_items = []
    new_results = []

    for i, entry in enumerate(batch_qs):
        question = entry["question"]
        key = f"{entry.get('source', '')}::{question}"

        if key in done_keys:
            if verbose:
                print(f"  [{offset+i+1}] SKIP (already evaluated)")
            continue

        try:
            t0 = time.time()
            docs = search_documents(question)
            t_search = time.time() - t0
        except Exception as e:
            print(f"\n  ERROR in retrieval ({e}). Saving progress and stopping.", flush=True)
            break

        if not docs:
            new_results.append({
                "id": entry["id"], "question": question, "name": entry["name"],
                "source": entry["source"], "content_kind": entry["content_kind"],
                "answer": "(no results)", "verdict": "faithful",
                "reason": "No search results — refusal", "skipped": True,
                "t_search": t_search, "t_llm": 0, "t_judge": 0,
            })
            continue

        context = format_context(docs)
        search_items.append({
            **entry, "index": offset + i, "docs": docs,
            "context": context, "t_search": t_search,
        })

        if (i + 1) % 10 == 0:
            print(f"  ... {i+1}/{total} searched", flush=True)

    print(f"  {len(search_items)} need LLM, {len(new_results)} auto-skipped", flush=True)

    if not search_items:
        if new_results:
            existing.extend(new_results)
            _save_results(existing)
            print(f"  Saved {len(new_results)} results -> {RESULTS_FILE}")
        return

    # Phase 2a: Generate answers (uses answer model)
    n_items = len(search_items)
    print(f"\nPhase 2a: Generating answers with {ollama_model} ({n_items} items)...", flush=True)
    answered_items = []

    for idx, item in enumerate(search_items):
        question = item["question"]
        docs = item["docs"]
        try:
            t0 = time.time()
            answer, _ = chat(question, documents=docs)
            t_llm = time.time() - t0
        except Exception as e:
            print(f"\n  ERROR generating answer #{idx+1} ({e}). Stopping generation.", flush=True)
            break

        item["answer_full"] = answer
        item["answer"] = answer[:500]
        item["t_llm"] = t_llm
        answered_items.append(item)

        if (idx + 1) % 10 == 0 or verbose:
            print(f"  ... {idx+1}/{n_items} answers generated ({t_llm:.1f}s)", flush=True)

    print(f"  {len(answered_items)}/{n_items} answers generated", flush=True)

    if not answered_items:
        if new_results:
            existing.extend(new_results)
            _save_results(existing)
        return

    # Phase 2b: Judge answers (uses judge model — may be different from answer model)
    n_answered = len(answered_items)
    print(f"\nPhase 2b: Judging with {judge_model} ({n_answered} items)...", flush=True)
    checkpoint_counter = 0

    for idx, item in enumerate(answered_items):
        question = item["question"]
        context = item["context"]
        answer_for_judge = item.get("answer_full", item["answer"])
        # Strip **Zdroje:** citation section — these are metadata references,
        # not factual claims. Judging fabricated URLs as "unfaithful" is unfair.
        for marker in ("**Zdroje:**", "**Zdroje**", "Zdroje:"):
            if marker in answer_for_judge:
                answer_for_judge = answer_for_judge[:answer_for_judge.index(marker)].rstrip()

        try:
            t0 = time.time()
            result = judge_faithfulness(question, context, answer_for_judge, judge_url, judge_model)
            t_judge = time.time() - t0
        except Exception as e:
            print(f"\n  ERROR judging #{idx+1} ({e}). Saving checkpoint.", flush=True)
            result = {"verdict": "error", "reason": f"Judge connection failed: {e}", "skipped": False}
            t_judge = 0

        full_result = {
            "id": item["id"],
            "question": question,
            "name": item["name"],
            "source": item["source"],
            "content_kind": item["content_kind"],
            "answer": item["answer"],
            "verdict": result["verdict"],
            "reason": result["reason"],
            "skipped": result.get("skipped", False),
            "t_search": item["t_search"],
            "t_llm": item["t_llm"],
            "t_judge": t_judge,
        }
        new_results.append(full_result)
        checkpoint_counter += 1

        mark = {"faithful": "✅", "partial": "⚠️", "unfaithful": "❌"}.get(result["verdict"], "❓")
        if verbose or result["verdict"] in ("unfaithful", "partial", "error"):
            print(f"  [{idx+1}/{n_answered}] {mark} {result['verdict'].upper():12s} "
                  f"({item['t_search']:.1f}s+{item['t_llm']:.1f}s+{t_judge:.1f}s) "
                  f"{item['name'][:50]}")
            if result["verdict"] in ("unfaithful", "partial"):
                print(f"           Reason: {result['reason'][:120]}")
        elif (idx + 1) % 10 == 0:
            print(f"  ... {idx+1}/{n_answered} judged", flush=True)

        # Checkpoint save every 10 items to preserve progress
        if checkpoint_counter >= 10:
            existing.extend(new_results[-checkpoint_counter:])
            _save_results(existing)
            checkpoint_counter = 0

        # Stop on repeated connection errors
        if result["verdict"] == "error" and idx > 0:
            prev = new_results[-2]["verdict"] if len(new_results) >= 2 else None
            if prev == "error":
                print(f"\n  Two consecutive errors — saving and stopping.", flush=True)
                break

    # Save remaining uncheckpointed results
    if checkpoint_counter > 0:
        existing.extend(new_results[-checkpoint_counter:])
        _save_results(existing)

    print(f"\n✅ Batch done! Saved {len(new_results)} new results -> {RESULTS_FILE}")
    print(f"   Total accumulated: {len(existing)} results")

    # Mini report for this batch
    batch_evaluated = [r for r in new_results if r["verdict"] in ("faithful", "partial", "unfaithful")]
    if batch_evaluated:
        f_count = sum(1 for r in batch_evaluated if r["verdict"] == "faithful")
        print(f"   Batch: {f_count}/{len(batch_evaluated)} faithful ({100*f_count/len(batch_evaluated):.0f}%)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Faithfulness evaluation (LLM-as-judge, batch mode)")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--synthetic", action="store_true", help="Synthetic questions only")
    source_group.add_argument("--all", action="store_true", help="Both curated + synthetic")
    source_group.add_argument("--report", action="store_true", help="Print report from accumulated results")
    parser.add_argument("--batch", type=int, default=50, help="Batch size (default: 50)")
    parser.add_argument("--offset", type=int, default=0, help="Start from question N")
    parser.add_argument("--auto", action="store_true", help="Auto-continue from last evaluated question")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Parallel LLM calls (default: 1)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query details")
    parser.add_argument("--log", action="store_true", help="Write final report to log file")
    args = parser.parse_args()

    if args.report:
        results = _load_results()
        print_report(results)
        if args.log:
            ts = time.strftime("%d-%m-%Y-%H-%M-%S")
            log_path = os.path.join(LOG_DIR, f"faithfulness_{ts}.log")
            os.makedirs(LOG_DIR, exist_ok=True)
            import io
            buf = io.StringIO()
            # Redirect print to both stdout and buffer
            old_stdout = sys.stdout
            sys.stdout = buf
            print_report(results)
            sys.stdout = old_stdout
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(buf.getvalue())
            print(f"\n📄 Log saved to {log_path}")
        return

    # Load models only when actually running eval
    print("Loading models and DB...")
    import warnings
    warnings.filterwarnings("ignore")
    from backend.config import embedding_model
    from backend import search as _search_module
    _search_module.VERBOSE = False

    # Build question list
    questions = []
    if args.synthetic:
        questions = load_synthetic_questions()
    elif args.all:
        questions = load_curated_questions()
        questions += load_synthetic_questions()
    else:
        questions = load_curated_questions()

    if not questions:
        print("No questions to evaluate!")
        sys.exit(1)

    offset = args.offset
    if args.auto:
        offset = _auto_offset(questions)
        if offset >= len(questions):
            print(f"All {len(questions)} questions already evaluated!")
            print_report(_load_results())
            return
        print(f"Auto-continuing from offset {offset}")

    run_batch(questions, offset=offset, batch=args.batch,
              parallel=args.parallel, verbose=args.verbose)


if __name__ == "__main__":
    main()
