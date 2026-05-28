"""Database session management and initialization."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.db.models import Base


def create_db_engine(settings: Settings | None = None) -> Engine:
    settings = settings or get_settings()
    is_memory = settings.database_url == "sqlite:///:memory:"
    if not is_memory:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    kwargs: dict = {"connect_args": connect_args}
    if is_memory:
        kwargs["poolclass"] = StaticPool
    return create_engine(settings.database_url, **kwargs)


engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def configure_database(settings: Settings | None = None) -> None:
    """Rebind the global engine and session factory (used in tests)."""
    global engine, SessionLocal
    engine = create_db_engine(settings)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create all database tables."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency for database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
