"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the chatbot application."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # LLM
    llm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_API_KEY", "OPENAI_API_KEY"),
    )
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 60.0

    # Memory
    working_memory_window: int = 10
    vector_search_top_k: int = 5
    embedding_model: str = "hash"
    memory_importance_threshold: float = 0.3
    memory_decay_days: int = 90

    # Database
    database_url: str = "sqlite:///./data/chatbot.db"

    # Vector store
    faiss_index_path: str = "./data/faiss_index"

    # Logging
    log_level: str = "INFO"

    # App
    app_title: str = "Memory Chatbot"
    app_version: str = "1.0.0"

    @property
    def use_stub_llm(self) -> bool:
        """Return True when no API key is configured."""
        return not self.llm_api_key.strip()

    @property
    def data_dir(self) -> Path:
        """Ensure data directory exists."""
        path = Path("./data")
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
