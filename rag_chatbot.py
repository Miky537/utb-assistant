#!/usr/bin/env python3
"""
RAG Chatbot pro FAI UTB.
Propojuje Ollama (lokální LLM) s Qdrant (vektorová databáze, hybrid search).

Použití:
    python rag_chatbot.py

Požadavky:
    pip install qdrant-client[fastembed] sentence-transformers requests
    + běžící Ollama (ollama serve)
"""

import os
import time

import requests

# Import shared config and models
from config import (
    OLLAMA_URL, OLLAMA_MODEL, MIN_CE_RELEVANCE, MIN_CE_REJECT,
    _FAI_PROGRAMS,
    _CACHED_STUDY_OFFICE_POINTS, _CACHED_ADMISSIONS_POINTS,
    _CACHED_PROGRAM_POINTS, _CACHED_ACADEMIC_CALENDAR_POINTS,
    _CACHED_STUDY_RULES_POINTS,
    _startup_t0,
)

# Import intent detection
from intent import (
    _query_asks_subject_list, _query_program, _query_degree_level,
)

# Import authority cache initialization
from authority import _init_authority_cache

# Import search
from search import search_documents


# =============================================================================
# AUTHORITY CACHE INIT
# =============================================================================

_t = time.perf_counter()
print("🔄 Načítám cache autoritativních stránek a studijních programů...")
(
    _so, _adm, _prg, _cal, _sr, _prg_names,
) = _init_authority_cache()

# Populate the mutable global lists in config so all modules see the data
_CACHED_STUDY_OFFICE_POINTS.clear()
_CACHED_STUDY_OFFICE_POINTS.extend(_so)
_CACHED_ADMISSIONS_POINTS.clear()
_CACHED_ADMISSIONS_POINTS.extend(_adm)
_CACHED_PROGRAM_POINTS.clear()
_CACHED_PROGRAM_POINTS.extend(_prg)
_CACHED_ACADEMIC_CALENDAR_POINTS.clear()
_CACHED_ACADEMIC_CALENDAR_POINTS.extend(_cal)
_CACHED_STUDY_RULES_POINTS.clear()
_CACHED_STUDY_RULES_POINTS.extend(_sr)
_FAI_PROGRAMS.clear()
_FAI_PROGRAMS.extend(_prg_names)

print(f"✅ Cache připravena ({len(_FAI_PROGRAMS)} studijních programů)  ⏱ {time.perf_counter()-_t:.1f}s")
print(f"🚀 Celková inicializace: {time.perf_counter()-_startup_t0:.1f}s")

# LLM connectivity check & warm-up
_t = time.perf_counter()
print(f"🔄 Testuji připojení k LLM ({OLLAMA_URL})...")
try:
    _llm_resp = requests.get(OLLAMA_URL.replace("/api/generate", "/api/tags"), timeout=3)
    if _llm_resp.status_code == 200:
        print(f"✅ LLM dostupný  ⏱ {time.perf_counter()-_t:.2f}s\n")
    else:
        print(f"⚠️  LLM server odpovídá ale vrátil {_llm_resp.status_code}  ⏱ {time.perf_counter()-_t:.2f}s\n")
except Exception as _e:
    print(f"❌ LLM NEDOSTUPNÝ ({_e})  ⏱ {time.perf_counter()-_t:.2f}s")
    print(f"   → Odpovídání nebude fungovat. Zkontroluj VPN a Ollama server.\n")
else:
    _t = time.perf_counter()
    print(f"🔄 Zahřívám LLM model ({OLLAMA_MODEL})...")
    try:
        requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": "Hi", "stream": False,
                  "options": {"num_predict": 1}},
            timeout=30,
        )
        print(f"   ✅ Model připraven  ⏱ {time.perf_counter()-_t:.1f}s\n")
    except Exception as _we:
        print(f"   ⚠️  Warm-up selhal ({_we}) — první dotaz může být pomalejší\n")


# =============================================================================
# CONTEXT FORMATTING
# =============================================================================

def format_context(documents: list[dict]) -> str:
    """Formátuje nalezené dokumenty do kontextu pro LLM."""
    context_parts = []
    doc_num = 0
    i = 0
    while i < len(documents):
        doc = documents[i]

        # Merge consecutive pdf_table_row chunks from the same source
        if doc.get('content_kind') == 'pdf_table_row' and doc.get('source'):
            source = doc['source']
            group = []
            while i < len(documents) \
                    and documents[i].get('source') == source \
                    and documents[i].get('content_kind') == 'pdf_table_row':
                group.append(documents[i])
                i += 1

            doc_num += 1
            source_type = doc.get('source_type', '')
            type_label  = 'webová stránka' if source_type == 'web' else 'PDF dokument'
            ref      = doc.get('url') or doc.get('source', '')
            ref_line = f"\nZdroj ({type_label}): {ref}" if ref else f"\nZdroj ({type_label})"
            meta_lines = []
            if doc.get('program'):
                meta_lines.append(f"Studijní program: {doc['program']}")
            if doc.get('academic_year'):
                meta_lines.append(f"Akademický rok: {doc['academic_year']}")
            meta_block = ''.join(f"\n{l}" for l in meta_lines)

            rows = []
            for d in group:
                first = next((l for l in d.get('text', '').splitlines() if l.strip()), '')
                if first:
                    rows.append(first)

            legend   = "\nPředměty:"
            rows_text = '\n'.join(rows)
            context_parts.append(
                f"[Zdroj]\nNázev: {doc['title']}{ref_line}{meta_block}{legend}\n{rows_text}"
            )
            continue

        # Normal single-chunk document
        doc_num += 1
        source_type = doc.get('source_type', '')
        type_label = 'webová stránka' if source_type == 'web' else 'PDF dokument'
        ref = doc.get('url') or doc.get('source', '')
        ref_line = f"\nZdroj ({type_label}): {ref}" if ref else f"\nZdroj ({type_label})"
        meta_lines = []
        if doc.get('program'):
            meta_lines.append(f"Studijní program: {doc['program']}")
        if doc.get('academic_year'):
            meta_lines.append(f"Akademický rok: {doc['academic_year']}")
        if doc.get('page_number'):
            meta_lines.append(f"Strana: {doc['page_number']}")
        if doc.get('table_header'):
            meta_lines.append(f"Hlavička tabulky: {doc['table_header']}")
        if doc.get('page_category'):
            meta_lines.append(f"Kategorie: {doc['page_category']}")
        date_val = (doc.get('modified_at') or doc.get('published_at') or '')[:10]
        if date_val:
            meta_lines.append(f"Aktualizováno: {date_val}")
        meta_block = ''.join(f"\n{line}" for line in meta_lines)
        context_parts.append(f"[Zdroj]\nNázev: {doc['title']}{ref_line}{meta_block}\n{doc['text']}")
        i += 1

    return "\n\n".join(context_parts)


# =============================================================================
# LLM INTERFACE
# =============================================================================

def ask_ollama(prompt: str, context: str, stream: bool = False, low_confidence: bool = False) -> str:
    """Pošle dotaz do Ollama a vrátí odpověď. Při stream=True tiskne tokeny průběžně."""

    system_prompt = """Jsi AI asistent Fakulty aplikované informatiky (FAI) Univerzity Tomáše Bati ve Zlíně.

ZÁSADY:
1. Odpovídej VÝHRADNĚ na základě poskytnutého kontextu. Nepoužívej vlastní znalosti.
2. Pokud se dotaz netýká FAI, UTB ani studia (např. počasí, sport, politika), odpověz:
   "Mohu odpovídat pouze na otázky týkající se FAI UTB a studia."
3. Pokud odpověď v kontextu není nebo je nejasná, odpověz:
   "Na tuto otázku nemám v databázi dostatek informací."
4. Pokud kontext obsahuje data z více studijních programů a uživatel neupřesnil který,
   zeptej se na upřesnění a vypiš dostupné programy z kontextu.
5. U otázek na data, termíny a deadliny cituj přesný řádek ze zdroje.
   Nekombinuj, nezaokrouhluj a nepřepočítávej data.
6. Pokud je odpověď seznam (např. předměty), vypiš položky přesně tak jak jsou v kontextu.
7. Historické informace ignoruj, pokud je v kontextu uveden aktuální stav.
8. Neodpovídej na základě slabých nebo nejasných důkazů. Raději řekni, že nemáš dost informací."""

    low_confidence_note = (
        "\n[POZNÁMKA: Relevance nalezeného kontextu je nízká. "
        "Odpověz pouze pokud kontext dotaz jednoznačně zodpovídá, "
        "jinak řekni že nemáš dostatek informací.]\n"
        if low_confidence else ""
    )

    user_message = f"""KONTEXT Z DATABÁZE FAI:
{context}

---
DOTAZ: {prompt}
{low_confidence_note}
Odpověz striktně podle kontextu výše. Kontext nezmiňuj."""

    chat_url = OLLAMA_URL.replace("/api/generate", "/api/chat")
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": stream,
        "options": {
            "temperature": 0.1,
            "num_predict": 1200,
            "num_ctx": 16384,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        }
    }

    try:
        if stream:
            import json as _json
            collected = []
            _t_stream_start = time.perf_counter()
            _first_token_time = None
            with requests.post(chat_url, json=payload, stream=True, timeout=60) as resp:
                if resp.status_code != 200:
                    return f"Chyba API: {resp.status_code}"
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    try:
                        chunk = _json.loads(raw_line)
                    except ValueError:
                        continue
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        if _first_token_time is None:
                            _first_token_time = time.perf_counter() - _t_stream_start
                        print(token, end="", flush=True)
                        collected.append(token)
                    if chunk.get("done"):
                        break
            print()
            if _first_token_time is not None:
                print(f"   [⏱ první token: {_first_token_time:.1f}s]")
            return "".join(collected)
        else:
            response = requests.post(chat_url, json=payload, timeout=60)
            if response.status_code == 200:
                data = response.json()
                text = data.get('message', {}).get('content', '').strip()
                if not text:
                    err = data.get('error', data)
                    return f"⚠️ Prázdná odpověď od modelu. Ollama: {err}"
                return text
            else:
                return f"Chyba API: {response.status_code} — {response.text[:200]}"

    except requests.exceptions.ConnectionError:
        return "❌ Nelze se připojit k Ollama. Běží 'ollama serve'?"
    except requests.exceptions.Timeout:
        return "❌ Timeout - model odpovídá příliš dlouho"
    except Exception as e:
        return f"❌ Chyba: {e}"


# =============================================================================
# CHAT FUNCTION
# =============================================================================

def chat(user_input: str, documents: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Hlavní RAG funkce - vyhledá dokumenty a vygeneruje odpověď."""

    if documents is None:
        documents = search_documents(user_input)

    max_ce = getattr(documents, 'max_ce_score', None)
    if max_ce is not None and max_ce < MIN_CE_REJECT:
        return "Mohu odpovídat pouze na otázky týkající se FAI UTB a studia.", []
    if not documents:
        return "Na tuto otázku nemám v databázi dostatek informací.", []

    low_confidence = max_ce is not None and max_ce < MIN_CE_RELEVANCE

    if _query_asks_subject_list(user_input) and not _query_program(user_input):
        programmes = {d.get('program') for d in documents if d.get('program')}
        if len(programmes) < 2:
            programmes = set(_FAI_PROGRAMS)
        if programmes:
            prog_list = '\n'.join(f"- {p}" for p in sorted(programmes))
            return (
                f"Na FAI existuje více studijních programů. "
                f"Upřesněte prosím, který program máte na mysli:\n{prog_list}",
                documents,
            )

    context = format_context(documents)
    answer = ask_ollama(user_input, context, low_confidence=low_confidence)

    return answer, documents


# =============================================================================
# MAIN LOOP
# =============================================================================

def main():
    print("="*60)
    print("🎓 FAI UTB Asistent")
    print("="*60)
    print("Zeptej se na cokoliv ohledně studia na FAI.")
    print("Pro ukončení napiš 'quit' nebo 'exit'.\n")

    while True:
        try:
            user_input = input("👤 Ty: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Nashledanou!")
            break

        if not user_input:
            continue

        if user_input.lower() in ['quit', 'exit', 'bye', 'konec']:
            print("\n👋 Nashledanou!")
            break

        print("\n🔍 Hledám relevantní informace...")
        _t_query = time.perf_counter()

        documents = search_documents(user_input)

        max_ce = getattr(documents, 'max_ce_score', None)
        low_confidence = max_ce is not None and max_ce < MIN_CE_RELEVANCE
        if max_ce is not None and max_ce < MIN_CE_REJECT:
            answer = "Mohu odpovídat pouze na otázky týkající se FAI UTB a studia."
            sources = []
            print(f"\n🤖 Asistent: {answer}  (max_ce={max_ce:.2f})")
        elif not documents:
            answer = "Na tuto otázku nemám v databázi dostatek informací."
            sources = []
            print(f"\n🤖 Asistent: {answer}")
        elif _query_asks_subject_list(user_input) and not _query_program(user_input):
            programmes = {d.get('program') for d in documents if d.get('program')}
            if len(programmes) < 2:
                programmes = set(_FAI_PROGRAMS)
            if programmes:
                prog_list = '\n'.join(f"- {p}" for p in sorted(programmes))
                answer = (
                    f"Na FAI existuje více studijních programů. "
                    f"Upřesněte prosím, který program máte na mysli:\n{prog_list}"
                )
                sources = documents
                print(f"\n🤖 Asistent: {answer}")
            else:
                context = format_context(documents)
                _ctx_chars = len(context)
                print(f"   📤 Kontext: {_ctx_chars} znaků (~{_ctx_chars//4} tokenů)")
                _t = time.perf_counter()
                print(f"\n🤖 Asistent: ", end="", flush=True)
                answer = ask_ollama(user_input, context, stream=True, low_confidence=low_confidence)
                if not answer or answer.startswith("❌") or answer.startswith("⚠️") or answer.startswith("Chyba"):
                    print(answer)
                print(f"   ⏱ LLM generation: {time.perf_counter()-_t:.2f}s")
                sources = documents
        else:
            context = format_context(documents)
            _ctx_chars = len(context)
            print(f"   📤 Kontext: {_ctx_chars} znaků (~{_ctx_chars//4} tokenů)")
            if os.getenv("DEBUG_CONTEXT"):
                for _i, _d in enumerate(documents, 1):
                    _snippet = (_d.get('text') or '')[:120].replace('\n', ' ')
                    print(f"   [{_i}] {_d.get('title','')[:60]}  |  {_snippet}")
            _t = time.perf_counter()
            print(f"\n🤖 Asistent: ", end="", flush=True)
            answer = ask_ollama(user_input, context, stream=True, low_confidence=low_confidence)
            if not answer or answer.startswith("❌") or answer.startswith("⚠️") or answer.startswith("Chyba"):
                print(answer)
            print(f"   ⏱ LLM generation: {time.perf_counter()-_t:.2f}s")
            sources = documents

        print(f"   ⏱ QUERY TOTAL: {time.perf_counter()-_t_query:.2f}s")

        if sources:
            print("\n📚 Zdroje:")
            for i, src in enumerate(sources[:5], 1):
                title = src['title'][:50] + "..." if len(src['title']) > 50 else src['title']
                print(f"   {i}. {title}")
                if src['url']:
                    print(f"      {src['url']}")

        print("\n" + "-"*60 + "\n")


if __name__ == '__main__':
    main()
