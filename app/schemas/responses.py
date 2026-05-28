"""Pydantic response models."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class RetrievedMemory(BaseModel):
    memory_id: int
    memory_text: str
    similarity_score: float
    importance_score: float


class DebugInfo(BaseModel):
    retrieved_memories: list[RetrievedMemory] = Field(default_factory=list)
    working_memory_messages: list[dict[str, str]] = Field(default_factory=list)
    summaries: list[str] = Field(default_factory=list)
    prompt_size_chars: int = 0
    prompt_preview: str = ""
    latency_ms: float = 0.0
    memory_extraction_results: list[str] = Field(default_factory=list)
    used_stub_llm: bool = False


class ChatResponse(BaseModel):
    response: str
    session_id: int
    user_id: int
    debug: DebugInfo


class MemoryResponse(BaseModel):
    id: int
    user_id: int
    session_id: int | None
    memory_text: str
    importance_score: float
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    id: int
    role: str
    content: str
    created_at: datetime


class SessionResponse(BaseModel):
    id: int
    user_id: int
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_mode: str
    database: str
