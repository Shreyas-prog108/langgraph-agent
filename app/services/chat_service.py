"""Simple chat flow with long-term memory."""

from __future__ import annotations

import time

from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Message, Session as ChatSession
from app.llm.client import LLMClient
from app.llm.prompts import SYSTEM_PROMPT
from app.memory.short_term import ShortTermMemory
from app.schemas.requests import ChatRequest
from app.schemas.responses import ChatResponse, DebugInfo, RetrievedMemory
from app.services.memory_service import MemoryService
from app.utils.logging import get_logger, log_event

logger = get_logger(__name__)


class ChatService:
    """Handles one user message from storage through response generation."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMClient,
        memory_service: MemoryService,
        short_term_memory: ShortTermMemory,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.memory_service = memory_service
        self.short_term_memory = short_term_memory

    def _get_or_create_session(
        self,
        db: Session,
        user_id: int,
        session_id: int | None,
        first_message: str,
    ) -> ChatSession:
        if session_id:
            session = (
                db.query(ChatSession)
                .filter(ChatSession.id == session_id, ChatSession.user_id == user_id)
                .first()
            )
            if session:
                return session
            raise LookupError("Session not found")

        title = first_message[:50] + ("..." if len(first_message) > 50 else "")
        session = ChatSession(user_id=user_id, title=title)
        db.add(session)
        db.commit()
        db.refresh(session)
        return session

    async def process_message(self, db: Session, request: ChatRequest) -> ChatResponse:
        start = time.perf_counter()

        user = self.memory_service.get_or_create_user(db, request.user_id)
        session = self._get_or_create_session(
            db, user.id, request.session_id, request.message
        )

        user_msg = Message(session_id=session.id, role="user", content=request.message)
        db.add(user_msg)
        db.commit()

        recent_messages = self.short_term_memory.format_messages(
            self.short_term_memory.get_recent_messages(db, session.id)
        )
        retrieved_memories = self.memory_service.retrieve_relevant(
            db, user.id, request.message
        )
        context_text = self._build_context(retrieved_memories, recent_messages)

        llm_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": context_text},
            {"role": "user", "content": request.message},
        ]
        prompt_text = "\n".join(m["content"] for m in llm_messages)

        response_text = await self.llm_client.chat_completion(llm_messages)

        assistant_msg = Message(
            session_id=session.id, role="assistant", content=response_text
        )
        db.add(assistant_msg)
        db.commit()

        extracted = await self.memory_service.extract_and_store(
            db, user.id, session.id, request.message, response_text
        )

        latency_ms = (time.perf_counter() - start) * 1000

        debug = DebugInfo(
            retrieved_memories=retrieved_memories,
            working_memory_messages=[],
            prompt_size_chars=len(prompt_text),
            prompt_preview="",
            latency_ms=round(latency_ms, 2),
            memory_extraction_results=extracted,
            used_stub_llm=self.settings.use_stub_llm,
        )

        log_event(
            logger,
            "Chat request processed",
            user_message_length=len(request.message),
            session_id=session.id,
            retrieved_memory_count=len(retrieved_memories),
            similarities=[m.similarity_score for m in retrieved_memories],
            prompt_size=len(prompt_text),
            latency_ms=debug.latency_ms,
            memory_extraction_count=len(extracted),
            stub_llm=debug.used_stub_llm,
        )

        return ChatResponse(
            response=response_text,
            session_id=session.id,
            user_id=user.id,
            debug=debug,
        )

    def _build_context(
        self,
        retrieved_memories: list[RetrievedMemory],
        recent_messages: list[dict[str, str]],
    ) -> str:
        memory_block = (
            "\n".join(f"- {m.memory_text}" for m in retrieved_memories)
            or "No relevant saved memories found."
        )
        recent_block = (
            "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent_messages)
            or "No recent conversation yet."
        )
        return (
            "Use these saved memories only when they help answer the user.\n\n"
            f"Saved memories:\n{memory_block}\n\n"
            f"Recent conversation:\n{recent_block}"
        )
