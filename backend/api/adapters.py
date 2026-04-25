"""Shape adapters between the FastAPI contract and rag_chatbot.chat()."""
from .schemas import HistoryItem, Source

_SOURCE_SECTION_MARKER = "\n\n**Zdroje:**\n"
_MAX_SOURCES = 5


def history_to_tuples(items: list[HistoryItem]) -> list[tuple[str, str]]:
    """Pair user/assistant messages; raises ValueError if roles don't alternate."""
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
    """Dedupe doc dicts by URL into Source objects; appends #page=N for PDFs."""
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
    """Strip the trailing **Zdroje:** section; sources are returned structurally."""
    idx = answer.rfind(_SOURCE_SECTION_MARKER)
    if idx == -1:
        return answer
    return answer[:idx].rstrip()
