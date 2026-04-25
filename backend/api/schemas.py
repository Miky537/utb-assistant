"""Pydantic models — must stay in sync with frontend/src/types/api.ts."""
from typing import Literal
from pydantic import BaseModel, Field


class HistoryItem(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=800)
    # max_length must stay = rag_chatbot.MAX_HISTORY * 2 (user+assistant per turn).
    # Backend trims to the last MAX_HISTORY pairs in routes.py; the schema cap is
    # the wire-level safety net for misbehaving clients.
    history: list[HistoryItem] = Field(default_factory=list, max_length=12)


class Source(BaseModel):
    title: str
    url: str
    score: float | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    # Optional alternative phrasings emitted on the ABSTAIN_SOFT path
    # (`{"type":"rephrasings","items":[…]}` on the wire). Empty list when
    # the response landed in ANSWER / PARTIAL / AMBIGUOUS zones.
    rephrasings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal['ok']
    version: str


class ReadinessResponse(BaseModel):
    qdrant: bool
    bge: bool
    ollama: bool
