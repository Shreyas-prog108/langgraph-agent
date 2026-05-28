"""Memory management API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.dependencies import get_db, get_memory_service
from app.schemas.requests import MemoryCreateRequest
from app.schemas.responses import MemoryResponse, MessageResponse, SessionResponse
from app.services.memory_service import MemoryService

router = APIRouter(tags=["memory"])


@router.get("/memories", response_model=list[MemoryResponse])
def list_memories(
    user_id: int | None = Query(None),
    db: Session = Depends(get_db),
    memory_service: MemoryService = Depends(get_memory_service),
) -> list[MemoryResponse]:
    try:
        user = memory_service.get_or_create_user(db, user_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    memories = memory_service.list_memories(db, user.id)
    return [
        MemoryResponse(
            id=m.id,
            user_id=m.user_id,
            session_id=m.session_id,
            memory_text=m.memory_text,
            importance_score=m.importance_score,
            created_at=m.created_at,
            updated_at=m.updated_at,
        )
        for m in memories
    ]


@router.post("/memories", response_model=MemoryResponse)
def create_memory(
    request: MemoryCreateRequest,
    db: Session = Depends(get_db),
    memory_service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    from app.db.models import Session as ChatSession

    try:
        user = memory_service.get_or_create_user(db, request.user_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if request.session_id is not None:
        session = (
            db.query(ChatSession)
            .filter(ChatSession.id == request.session_id, ChatSession.user_id == user.id)
            .first()
        )
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

    memory = memory_service.add_memory_manual(
        db=db,
        user_id=user.id,
        memory_text=request.memory_text,
        importance_score=request.importance_score,
        session_id=request.session_id,
    )
    return MemoryResponse(
        id=memory.id,
        user_id=memory.user_id,
        session_id=memory.session_id,
        memory_text=memory.memory_text,
        importance_score=memory.importance_score,
        created_at=memory.created_at,
        updated_at=memory.updated_at,
    )


@router.delete("/memories/{memory_id}")
def delete_memory(
    memory_id: int,
    user_id: int | None = Query(None),
    db: Session = Depends(get_db),
    memory_service: MemoryService = Depends(get_memory_service),
) -> dict[str, str]:
    try:
        user = memory_service.get_or_create_user(db, user_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not memory_service.delete_memory(db, memory_id, user.id):
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"status": "deleted", "memory_id": str(memory_id)}


@router.get("/sessions", response_model=list[SessionResponse])
def list_sessions(
    user_id: int | None = Query(None),
    db: Session = Depends(get_db),
    memory_service: MemoryService = Depends(get_memory_service),
) -> list[SessionResponse]:
    from app.db.models import Session as ChatSession

    try:
        user = memory_service.get_or_create_user(db, user_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    sessions = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == user.id)
        .order_by(ChatSession.updated_at.desc())
        .all()
    )
    return [
        SessionResponse(
            id=s.id,
            user_id=s.user_id,
            title=s.title,
            created_at=s.created_at,
            updated_at=s.updated_at,
            message_count=len(s.messages),
        )
        for s in sessions
    ]


@router.get("/sessions/{session_id}/messages", response_model=list[MessageResponse])
def get_session_messages(
    session_id: int,
    user_id: int | None = Query(None),
    db: Session = Depends(get_db),
    memory_service: MemoryService = Depends(get_memory_service),
) -> list[MessageResponse]:
    from app.db.models import Message, Session as ChatSession

    try:
        user = memory_service.get_or_create_user(db, user_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    session = (
        db.query(ChatSession)
        .filter(ChatSession.id == session_id, ChatSession.user_id == user.id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    messages = (
        db.query(Message)
        .filter(Message.session_id == session.id)
        .order_by(Message.created_at.asc())
        .all()
    )
    return [
        MessageResponse(
            id=m.id,
            role=m.role,
            content=m.content,
            created_at=m.created_at,
        )
        for m in messages
    ]


@router.get("/profile")
def get_user_profile(
    user_id: int | None = Query(None),
    db: Session = Depends(get_db),
    memory_service: MemoryService = Depends(get_memory_service),
) -> dict[str, str]:
    """Bonus: user profile generated from memories."""
    try:
        user = memory_service.get_or_create_user(db, user_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    profile = memory_service.generate_user_profile(db, user.id)
    return {"user_id": str(user.id), "profile": profile}
