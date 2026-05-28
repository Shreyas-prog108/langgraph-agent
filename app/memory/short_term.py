"""Layer 1 — Working memory: rolling window of recent conversation turns."""

from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Message


class ShortTermMemory:
    """Maintains recent conversation context within a configurable window."""

    def __init__(self, settings: Settings) -> None:
        self.window_size = settings.working_memory_window

    def get_recent_messages(
        self,
        db: Session,
        session_id: int,
    ) -> list[Message]:
        return (
            db.query(Message)
            .filter(Message.session_id == session_id)
            .order_by(Message.created_at.desc())
            .limit(self.window_size * 2)
            .all()[::-1]
        )

    def format_messages(self, messages: list[Message]) -> list[dict[str, str]]:
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    def count_active_messages(self, db: Session, session_id: int) -> int:
        return db.query(Message).filter(Message.session_id == session_id).count()
