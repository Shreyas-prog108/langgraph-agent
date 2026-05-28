"""Layer 2 — Episodic memory: persistent user facts in SQLite."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Memory


class LongTermMemory:
    """CRUD operations for episodic memories stored in SQLite."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def create(
        self,
        db: Session,
        user_id: int,
        memory_text: str,
        importance_score: float = 0.5,
        session_id: int | None = None,
        faiss_id: int | None = None,
    ) -> Memory:
        memory = Memory(
            user_id=user_id,
            session_id=session_id,
            memory_text=memory_text,
            importance_score=importance_score,
            faiss_id=faiss_id,
        )
        db.add(memory)
        db.commit()
        db.refresh(memory)
        return memory

    def get_by_id(self, db: Session, memory_id: int) -> Memory | None:
        return db.query(Memory).filter(Memory.id == memory_id).first()

    def list_for_user(
        self,
        db: Session,
        user_id: int,
        limit: int = 100,
    ) -> list[Memory]:
        return (
            db.query(Memory)
            .filter(Memory.user_id == user_id)
            .order_by(Memory.importance_score.desc(), Memory.created_at.desc())
            .limit(limit)
            .all()
        )

    def delete(self, db: Session, memory_id: int) -> bool:
        memory = self.get_by_id(db, memory_id)
        if not memory:
            return False
        db.delete(memory)
        db.commit()
        return True

    def update(
        self,
        db: Session,
        memory_id: int,
        memory_text: str | None = None,
        importance_score: float | None = None,
    ) -> Memory | None:
        memory = self.get_by_id(db, memory_id)
        if not memory:
            return None
        if memory_text is not None:
            memory.memory_text = memory_text
        if importance_score is not None:
            memory.importance_score = importance_score
        memory.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(memory)
        return memory

    def apply_decay(self, db: Session, user_id: int) -> int:
        """Reduce importance of old memories (bonus feature)."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.settings.memory_decay_days)
        memories = (
            db.query(Memory)
            .filter(Memory.user_id == user_id, Memory.created_at < cutoff)
            .all()
        )
        count = 0
        for memory in memories:
            if memory.importance_score > 0.1:
                memory.importance_score = max(0.1, memory.importance_score * 0.9)
                count += 1
        if count:
            db.commit()
        return count
