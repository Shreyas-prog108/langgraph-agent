"""Memory extraction and management service."""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import User
from app.llm.client import LLMClient
from app.llm.prompts import MEMORY_EXTRACTION_PROMPT
from app.memory.long_term import LongTermMemory
from app.memory.vector_store import VectorStore
from app.schemas.responses import RetrievedMemory
from app.utils.logging import get_logger, log_event

logger = get_logger(__name__)

DEFAULT_USER = "demo_user"


class MemoryService:
    """Handles memory extraction, storage, and retrieval operations."""

    def __init__(
        self,
        settings: Settings,
        long_term: LongTermMemory,
        vector_store: VectorStore,
        llm_client: LLMClient,
    ) -> None:
        self.settings = settings
        self.long_term = long_term
        self.vector_store = vector_store
        self.llm_client = llm_client

    def get_or_create_user(self, db: Session, user_id: int | None = None) -> User:
        if user_id:
            user = db.query(User).filter(User.id == user_id).first()
            if user:
                return user
            raise LookupError("User not found")
        user = db.query(User).filter(User.username == DEFAULT_USER).first()
        if not user:
            user = User(username=DEFAULT_USER)
            db.add(user)
            db.commit()
            db.refresh(user)
        return user

    async def extract_and_store(
        self,
        db: Session,
        user_id: int,
        session_id: int,
        user_message: str,
        assistant_message: str,
    ) -> list[str]:
        conversation = f"USER: {user_message}\nASSISTANT: {assistant_message}"
        prompt = MEMORY_EXTRACTION_PROMPT.format(conversation=conversation)

        raw = await self.llm_client.chat_completion(
            [
                {
                    "role": "system",
                    "content": "You extract long-term memories from conversations.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )

        extracted = self._parse_extraction(raw)
        stored_texts: list[str] = []

        for item in extracted:
            text = item.get("memory_text", "").strip()
            importance = float(item.get("importance_score", 0.5))
            if not text or importance < self.settings.memory_importance_threshold:
                continue

            memory = self.long_term.create(
                db=db,
                user_id=user_id,
                memory_text=text,
                importance_score=importance,
                session_id=session_id,
            )
            faiss_id = self.vector_store.add(memory.id, text)
            memory.faiss_id = faiss_id
            db.commit()
            stored_texts.append(text)

        log_event(
            logger,
            "Memory extraction completed",
            extracted_count=len(extracted),
            stored_count=len(stored_texts),
        )
        return stored_texts

    def _parse_extraction(self, raw: str) -> list[dict[str, Any]]:
        raw = raw.strip()
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass

        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                pass
        return []

    def retrieve_relevant(
        self,
        db: Session,
        user_id: int,
        query: str,
    ) -> list[RetrievedMemory]:
        """Find memories related to the current message."""
        search_results = self.vector_store.search(
            query,
            top_k=self.settings.vector_search_top_k,
        )
        memories: list[RetrievedMemory] = []

        for result in search_results:
            memory = self.long_term.get_by_id(db, result.memory_id)
            if memory and memory.user_id == user_id:
                memories.append(
                    RetrievedMemory(
                        memory_id=memory.id,
                        memory_text=memory.memory_text,
                        similarity_score=round(result.similarity_score, 4),
                        importance_score=memory.importance_score,
                    )
                )

        log_event(
            logger,
            "Relevant memories retrieved",
            query_length=len(query),
            results_count=len(memories),
            similarities=[m.similarity_score for m in memories],
        )
        return memories

    def add_memory_manual(
        self,
        db: Session,
        user_id: int,
        memory_text: str,
        importance_score: float = 0.5,
        session_id: int | None = None,
    ):
        memory = self.long_term.create(
            db=db,
            user_id=user_id,
            memory_text=memory_text,
            importance_score=importance_score,
            session_id=session_id,
        )
        faiss_id = self.vector_store.add(memory.id, memory_text)
        memory.faiss_id = faiss_id
        db.commit()
        db.refresh(memory)
        return memory

    def delete_memory(self, db: Session, memory_id: int, user_id: int) -> bool:
        memory = self.long_term.get_by_id(db, memory_id)
        if not memory or memory.user_id != user_id:
            return False
        self.vector_store.remove(memory_id)
        return self.long_term.delete(db, memory_id)

    def list_memories(self, db: Session, user_id: int, limit: int = 100):
        return self.long_term.list_for_user(db, user_id, limit=limit)

    def generate_user_profile(self, db: Session, user_id: int) -> str:
        """Generate a simple profile from stored memories."""
        memories = self.list_memories(db, user_id, limit=20)
        if not memories:
            return "No profile information available yet."
        facts = [f"- {m.memory_text}" for m in memories]
        return "User Profile:\n" + "\n".join(facts)
