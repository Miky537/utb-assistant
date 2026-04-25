"""Pydantic models; must stay in sync with frontend/src/types/api.ts."""
from typing import Literal
from pydantic import BaseModel, Field


class HistoryItem(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=800)
    # max_length must stay = rag_chatbot.MAX_HISTORY * 2 (user+assistant per turn).
    history: list[HistoryItem] = Field(default_factory=list, max_length=12)


class Source(BaseModel):
    title: str
    url: str
    score: float | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    rephrasings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal['ok']
    version: str


class ReadinessResponse(BaseModel):
    qdrant: bool
    bge: bool
    ollama: bool
