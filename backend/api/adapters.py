"""Shape adapters between the FastAPI contract and backend.rag_chatbot.chat()."""
from .schemas import HistoryItem, Source

_SOURCE_SECTION_MARKER = "\n\n**Zdroje:**\n"
_MAX_SOURCES = 5


def history_to_tuples(items: list[HistoryItem]) -> list[tuple[str, str]]:
    """Pair user/assistant messages into tuples consumed by rag_chatbot.chat().

    Drops a trailing unpaired user message (the current turn is passed separately).
    Raises ValueError if roles don't alternate correctly.
    """
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(items) - 1:
        u, a = items[i], items[i + 1]
        if u.role != 'user' or a.role != 'assistant':
            raise ValueError("history must alternate user → assistant")
        pairs.append((u.content, a.content))
        i += 2
    return pairs


def docs_to_sources(docs: list[dict]) -> list[Source]:
    """Project the doc-dict list returned by rag_chatbot.chat() to the public Source shape.

    - Dedupe by URL (first occurrence wins)
    - Append `#page=N` for PDFs
    - Cap at _MAX_SOURCES
    """
    sources: list[Source] = []
    seen: set[str] = set()
    for doc in docs:
        url = doc.get('url') or doc.get('source') or ''
        if not url or url in seen:
            continue
        seen.add(url)
        page = doc.get('page_number')
        if page and doc.get('source_type') == 'pdf':
            url = f"{url}#page={page}"
        score = doc.get('score')
        sources.append(Source(
            title=doc.get('title') or 'Zdroj',
            url=url,
            score=float(score) if isinstance(score, (int, float)) else None,
        ))
        if len(sources) >= _MAX_SOURCES:
            break
    return sources


def strip_source_links(answer: str) -> str:
    """Remove the trailing **Zdroje:** section that rag_chatbot._append_source_links appends.

    Sources are returned structurally in ChatResponse.sources, so the inline list
    would just duplicate them in the UI.
    """
    idx = answer.rfind(_SOURCE_SECTION_MARKER)
    if idx == -1:
        return answer
    return answer[:idx].rstrip()
