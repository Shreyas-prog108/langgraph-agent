"""Pydantic request models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000, description="User message")
    session_id: int | None = Field(None, description="Existing session ID")
    user_id: int | None = Field(None, description="User ID (defaults to demo user)")


class MemoryCreateRequest(BaseModel):
    memory_text: str = Field(..., min_length=1, max_length=2000)
    importance_score: float = Field(0.5, ge=0.0, le=1.0)
    user_id: int | None = None
    session_id: int | None = None
