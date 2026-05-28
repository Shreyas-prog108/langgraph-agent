"""FastAPI dependency injection container."""

from functools import lru_cache

from fastapi import Depends
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.database import get_db
from app.llm.client import LLMClient, create_llm_client
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ShortTermMemory
from app.memory.vector_store import VectorStore
from app.services.chat_service import ChatService
from app.services.memory_service import MemoryService


@lru_cache
def _get_vector_store_cached(settings_json: str) -> VectorStore:
    return VectorStore(Settings.model_validate_json(settings_json))


@lru_cache
def _get_short_term_memory_cached(settings_json: str) -> ShortTermMemory:
    return ShortTermMemory(Settings.model_validate_json(settings_json))


@lru_cache
def _get_long_term_memory_cached(settings_json: str) -> LongTermMemory:
    return LongTermMemory(Settings.model_validate_json(settings_json))


@lru_cache
def _get_llm_client_cached(settings_json: str) -> LLMClient:
    return create_llm_client(Settings.model_validate_json(settings_json))


def _settings_cache_key(settings: Settings) -> str:
    return settings.model_dump_json()


def get_vector_store(settings: Settings = Depends(get_settings)) -> VectorStore:
    return _get_vector_store_cached(_settings_cache_key(settings))


def get_short_term_memory(settings: Settings = Depends(get_settings)) -> ShortTermMemory:
    return _get_short_term_memory_cached(_settings_cache_key(settings))


def get_long_term_memory(settings: Settings = Depends(get_settings)) -> LongTermMemory:
    return _get_long_term_memory_cached(_settings_cache_key(settings))


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    return _get_llm_client_cached(_settings_cache_key(settings))


def get_memory_service(
    settings: Settings = Depends(get_settings),
    long_term: LongTermMemory = Depends(get_long_term_memory),
    vector_store: VectorStore = Depends(get_vector_store),
    llm_client: LLMClient = Depends(get_llm_client),
) -> MemoryService:
    return MemoryService(settings, long_term, vector_store, llm_client)


def get_chat_service(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
    memory_service: MemoryService = Depends(get_memory_service),
    short_term_memory: ShortTermMemory = Depends(get_short_term_memory),
) -> ChatService:
    return ChatService(settings, llm_client, memory_service, short_term_memory)


def clear_dependency_caches() -> None:
    """Clear cached singletons (used in tests)."""
    _get_vector_store_cached.cache_clear()
    _get_short_term_memory_cached.cache_clear()
    _get_long_term_memory_cached.cache_clear()
    _get_llm_client_cached.cache_clear()


__all__ = ["get_db", "get_settings", "get_chat_service", "get_memory_service"]
